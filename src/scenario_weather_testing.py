    #!/usr/bin/env python3
"""
Scenario evaluation wrapper for the accuracy-first wind forecasting model.

This script extends `accuracy_first_weather_soh_power.py` by training the same
model and then evaluating multiple future-weather scenarios on the 2017 test
windows:

- oracle       : realized future weather / possible power (upper bound)
- persistence  : repeat last observed weather / possible power across horizon
- lag_-k       : use stale measured weather shifted backward by k steps
- lead_+k      : optional non-causal sensitivity test using future-shifted weather

Why this exists:
- the accuracy-first model uses realized future weather and possible power,
  which is useful as an offline upper bound but not a realistic deployment test.
- this wrapper lets you quantify how much performance drops when future weather
  is stale or replaced by a simple persistence proxy.

Expected files in DATA_DIR:
    data_forecasting_T01.xlsx
    data_forecasting_T06.xlsx
    data_forecasting_T07.xlsx
    data_forecasting_T11.xlsx

Outputs:
    results_scenario_testing/
        history_H36.csv, ...
        oracle_predictions_H36.csv, ...
        persistence_predictions_H36.csv, ...
        lag_m3_predictions_H36.csv, ...
        scenario_metrics_summary.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import accuracy_first_weather_soh_power as af


CALENDAR_ENDINGS = ("_HourSin", "_HourCos", "_DOYSin", "_DOYCos")


def parse_int_list(text: str) -> List[int]:
    text = text.strip()
    if not text:
        return []
    return [int(x.strip()) for x in text.split(",") if x.strip()]


@dataclass
class ScenarioConfig:
    name: str
    mode: str  # oracle | persistence | lag | lead
    steps: int = 0


def default_scenarios(lag_steps: Sequence[int], lead_steps: Sequence[int]) -> List[ScenarioConfig]:
    out = [ScenarioConfig(name="oracle", mode="oracle")]
    out.append(ScenarioConfig(name="persistence", mode="persistence"))
    for k in lag_steps:
        if k > 0:
            out.append(ScenarioConfig(name=f"lag_m{k}", mode="lag", steps=k))
    for k in lead_steps:
        if k > 0:
            out.append(ScenarioConfig(name=f"lead_p{k}", mode="lead", steps=k))
    return out


class ScenarioHybridDataset(Dataset):
    """
    Test-time dataset with scenario-specific future known covariates.

    Important:
    - `x_hist` and `x_state` remain unchanged.
    - only `x_fut` and `future_possible` are altered according to the scenario.
    - deterministic calendar features are kept as actual future values.
    """

    def __init__(self,
                 hist_arr: np.ndarray,
                 state_arr: np.ndarray,
                 fut_arr: np.ndarray,
                 power_arr: np.ndarray,
                 possible_power_arr: np.ndarray,
                 seq_len: int,
                 pred_len: int,
                 valid_indices: np.ndarray,
                 weather_fut_idx: Sequence[int],
                 calendar_fut_idx: Sequence[int],
                 scenario: ScenarioConfig):
        self.hist_arr = hist_arr
        self.state_arr = state_arr
        self.fut_arr = fut_arr
        self.power_arr = power_arr
        self.possible_power_arr = possible_power_arr
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.valid_indices = np.asarray(valid_indices, dtype=np.int64)
        self.weather_fut_idx = np.asarray(weather_fut_idx, dtype=np.int64)
        self.calendar_fut_idx = np.asarray(calendar_fut_idx, dtype=np.int64)
        self.scenario = scenario

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _shifted_indices(self, start_idx: int, end_idx: int, delta: int) -> np.ndarray:
        idx = np.arange(start_idx, end_idx, dtype=np.int64) + delta
        return np.clip(idx, 0, len(self.fut_arr) - 1)

    def __getitem__(self, idx: int):
        start = int(self.valid_indices[idx])
        s = start
        e = start + self.seq_len
        f = e + self.pred_len

        x_hist = self.hist_arr[s:e]
        x_state = self.state_arr[s:e]
        true_power = self.power_arr[e:f]

        # start with oracle future values
        x_fut = self.fut_arr[e:f].copy()
        future_possible = self.possible_power_arr[e:f].copy()

        if self.scenario.mode == "oracle":
            pass

        elif self.scenario.mode == "lag":
            idx_shift = self._shifted_indices(e, f, -self.scenario.steps)
            x_fut[:, self.weather_fut_idx] = self.fut_arr[idx_shift][:, self.weather_fut_idx]
            future_possible = self.possible_power_arr[idx_shift]
            # keep actual future calendar features
            if len(self.calendar_fut_idx) > 0:
                x_fut[:, self.calendar_fut_idx] = self.fut_arr[e:f][:, self.calendar_fut_idx]

        elif self.scenario.mode == "lead":
            idx_shift = self._shifted_indices(e, f, +self.scenario.steps)
            x_fut[:, self.weather_fut_idx] = self.fut_arr[idx_shift][:, self.weather_fut_idx]
            future_possible = self.possible_power_arr[idx_shift]
            if len(self.calendar_fut_idx) > 0:
                x_fut[:, self.calendar_fut_idx] = self.fut_arr[e:f][:, self.calendar_fut_idx]

        elif self.scenario.mode == "persistence":
            last_row = self.fut_arr[e - 1]
            x_fut[:, self.weather_fut_idx] = last_row[self.weather_fut_idx]
            # keep actual future calendar features
            if len(self.calendar_fut_idx) > 0:
                x_fut[:, self.calendar_fut_idx] = self.fut_arr[e:f][:, self.calendar_fut_idx]
            future_possible = np.repeat(self.possible_power_arr[e - 1:e], repeats=self.pred_len, axis=0)

        else:
            raise ValueError(f"Unknown scenario mode: {self.scenario.mode}")

        return (
            torch.from_numpy(x_hist),
            torch.from_numpy(x_state),
            torch.from_numpy(x_fut),
            torch.from_numpy(true_power),
            torch.from_numpy(future_possible),
        )


@torch.no_grad()
def predict_scenario(model: torch.nn.Module,
                     loader: DataLoader,
                     device: torch.device,
                     sample_stride: int = 1):
    model.eval()
    sample_stride = max(1, int(sample_stride))
    sample_offset = 0

    all_pred_power = []
    all_true_power = []
    all_pred_ratio = []

    for x_hist, x_state, x_fut, true_power, fut_possible in loader:
        x_hist = x_hist.to(device)
        x_state = x_state.to(device)
        x_fut = x_fut.to(device)
        fut_possible = fut_possible.to(device)

        pred_ratio = model(x_hist, x_state, x_fut)
        pred_power = pred_ratio * fut_possible

        if sample_stride == 1:
            all_pred_power.append(pred_power.cpu().numpy())
            all_true_power.append(true_power.numpy())
            all_pred_ratio.append(pred_ratio.cpu().numpy())
        else:
            idx = np.arange(sample_offset, sample_offset + x_hist.size(0))
            keep_idx = np.flatnonzero((idx % sample_stride) == 0)
            if keep_idx.size > 0:
                kt_gpu = torch.as_tensor(keep_idx, device=pred_ratio.device, dtype=torch.long)
                kt_cpu = torch.as_tensor(keep_idx, dtype=torch.long)
                all_pred_power.append(pred_power.index_select(0, kt_gpu).cpu().numpy())
                all_true_power.append(true_power.index_select(0, kt_cpu).numpy())
                all_pred_ratio.append(pred_ratio.index_select(0, kt_gpu).cpu().numpy())
        sample_offset += x_hist.size(0)

    pred_power = np.concatenate(all_pred_power, axis=0) if all_pred_power else np.empty((0,))
    true_power = np.concatenate(all_true_power, axis=0) if all_true_power else np.empty((0,))
    pred_ratio = np.concatenate(all_pred_ratio, axis=0) if all_pred_ratio else np.empty((0,))
    return pred_power, true_power, pred_ratio


def save_scenario_prediction_table(pred_power: np.ndarray,
                                   true_power: np.ndarray,
                                   pred_ratio: np.ndarray,
                                   target_cols: Sequence[str],
                                   out_path: Path) -> None:
    rows = []
    for ti, target_col in enumerate(target_cols):
        rows.append(pd.DataFrame({
            "target": target_col,
            "pred_kw": pred_power[:, :, ti].ravel(),
            "true_kw": true_power[:, :, ti].ravel(),
            "pred_ratio": pred_ratio[:, :, ti].ravel(),
        }))
    pd.concat(rows, ignore_index=True).to_csv(out_path, index=False)


def scenario_indices(fut_cols: Sequence[str]) -> tuple[list[int], list[int]]:
    calendar_idx = [i for i, c in enumerate(fut_cols) if c.endswith(CALENDAR_ENDINGS)]
    weather_idx = [i for i in range(len(fut_cols)) if i not in calendar_idx]
    return weather_idx, calendar_idx


def build_test_scenario_loader(bundle: af.ArrayBundle,
                               df_val: pd.DataFrame,
                               df_test: pd.DataFrame,
                               seq_len: int,
                               pred_len: int,
                               batch_size: int,
                               scenario: ScenarioConfig) -> DataLoader:
    pos_train, pos_val, pos_test = af.make_possible_power_arrays(df_val, df_val, df_test)  # train unused
    _ = pos_train  # silence lint-like concerns

    # mimic af.build_loaders_real pooling of 2017 windows before split
    hist_2017 = np.concatenate([bundle.hist_arr_val, bundle.hist_arr_test], axis=0)
    state_2017 = np.concatenate([bundle.state_arr_val, bundle.state_arr_test], axis=0)
    fut_2017 = np.concatenate([bundle.fut_arr_val, bundle.fut_arr_test], axis=0)
    power_2017 = np.concatenate([bundle.power_arr_val, bundle.power_arr_test], axis=0)
    pos_2017 = np.concatenate([pos_val, pos_test], axis=0)
    valid_2017 = np.concatenate([bundle.valid_mask_val, bundle.valid_mask_test])

    ds_2017 = af.HybridDataset(
        hist_2017, state_2017, fut_2017,
        np.zeros_like(power_2017, dtype=np.float32),  # ratio not used here
        power_2017, pos_2017,
        seq_len, pred_len, valid_mask=valid_2017,
    )
    total_valid = len(ds_2017)
    half = total_valid // 2
    test_valid_indices = ds_2017.valid_indices[half:]

    weather_idx, calendar_idx = scenario_indices(bundle.fut_cols)

    ds_test = ScenarioHybridDataset(
        hist_arr=hist_2017,
        state_arr=state_2017,
        fut_arr=fut_2017,
        power_arr=power_2017,
        possible_power_arr=pos_2017,
        seq_len=seq_len,
        pred_len=pred_len,
        valid_indices=test_valid_indices,
        weather_fut_idx=weather_idx,
        calendar_fut_idx=calendar_idx,
        scenario=scenario,
    )
    return DataLoader(ds_test, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)


def train_model_per_horizon(bundle: af.ArrayBundle,
                            df_train: pd.DataFrame,
                            df_val: pd.DataFrame,
                            df_test: pd.DataFrame,
                            out_dir: Path,
                            hp: Dict[str, int | float],
                            device: torch.device) -> dict[int, af.RatioForecaster]:
    models: dict[int, af.RatioForecaster] = {}

    for pred_len in af.PRED_LENS:
        seq_len = af.get_seq_len(pred_len, int(hp["seq_len_factor"]))
        print("\n" + "=" * 70)
        print(f"Training H={pred_len} | seq_len={seq_len}")

        dl_train, dl_val, _ = af.build_loaders_real(
            bundle, df_train, df_val, df_test, seq_len, pred_len, int(hp["batch_size"])
        )
        if len(dl_train.dataset) == 0 or len(dl_val.dataset) == 0:
            raise ValueError(f"No valid windows for horizon H={pred_len}")

        model = af.RatioForecaster(
            hist_dim=bundle.hist_dim,
            state_dim=bundle.state_dim,
            fut_dim=bundle.fut_dim,
            n_targets=bundle.n_targets,
            cont_hidden=int(hp["cont_hidden"]),
            state_hidden=int(hp["state_hidden"]),
            fut_hidden=int(hp["fut_hidden"]),
            fusion_hidden=int(hp["fusion_hidden"]),
            dropout=float(hp["dropout"]),
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(hp["lr"]),
            weight_decay=float(hp["weight_decay"]),
        )

        best_val_loss = np.inf
        best_state = None
        no_improve = 0
        history_rows = []

        for epoch in range(1, int(hp["epochs"]) + 1):
            tr_loss, tr_ratio, tr_power = af.train_one_epoch(
                model, dl_train, optimizer, device, epoch, int(hp["epochs"]),
                float(hp["ratio_loss_w"]), float(hp["power_loss_w"])
            )
            val_out, _, _, _, _ = af.evaluate(
                model, dl_val, device,
                float(hp["ratio_loss_w"]), float(hp["power_loss_w"]),
                collect_outputs=False
            )
            vl_loss = val_out["loss"]

            history_rows.append({
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_ratio_loss": tr_ratio,
                "train_power_loss": tr_power,
                "val_loss": val_out["loss"],
                "val_ratio_loss": val_out["ratio_loss"],
                "val_power_loss": val_out["power_loss"],
            })

            if vl_loss < best_val_loss:
                best_val_loss = vl_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            print(
                f"Epoch {epoch:03d} | train={tr_loss:.5f} (r={tr_ratio:.5f}, p={tr_power:.5f}) | "
                f"val={val_out['loss']:.5f} (r={val_out['ratio_loss']:.5f}, p={val_out['power_loss']:.5f}) | "
                f"best={best_val_loss:.5f}"
            )

            if no_improve >= int(hp["patience"]):
                print(f"Early stopping at epoch {epoch}")
                break

        if best_state is None:
            raise RuntimeError(f"No best model for H={pred_len}")

        model.load_state_dict(best_state)
        torch.save(model.state_dict(), out_dir / "checkpoints" / f"model_H{pred_len}.pt")
        pd.DataFrame(history_rows).to_csv(out_dir / f"history_H{pred_len}.csv", index=False)
        models[pred_len] = model

    return models


def prepare_data(data_dir: Path):
    df_all = af.merge_turbines(data_dir, af.TURBINES)
    df_all = af.apply_make_features(df_all, af.TURBINES)

    df_train_raw, df_val_raw, df_test_raw = af.split_by_year(df_all)
    feature_cols_raw = [c for c in df_all.columns if c != af.TIME_COL]

    df_train = af.fill_missing(df_train_raw, feature_cols_raw)
    df_val = af.fill_missing(df_val_raw, feature_cols_raw)
    df_test = af.fill_missing(df_test_raw, feature_cols_raw)

    print(f"Merged shape: {df_all.shape}")
    print(f"Train/Val/Test rows: {len(df_train)} / {len(df_val)} / {len(df_test)}")

    df_train, df_val, df_test = af.build_soh_features(df_train, df_val, df_test, af.TURBINES)
    df_train, df_val, df_test = af.fit_power_curve_residuals(df_train, df_val, df_test, af.TURBINES)

    df_train = af.add_peer_features(df_train, af.TURBINES)
    df_val = af.add_peer_features(df_val, af.TURBINES)
    df_test = af.add_peer_features(df_test, af.TURBINES)

    hist_like_cols = [c for c in df_train.columns if c != af.TIME_COL]
    df_train = af.fill_missing(df_train, hist_like_cols)
    df_val = af.fill_missing(df_val, hist_like_cols)
    df_test = af.fill_missing(df_test, hist_like_cols)

    bundle = af.build_arrays(df_train, df_val, df_test, af.TURBINES)
    print(f"History features: {len(bundle.hist_cols)}")
    print(f"Future known features: {len(bundle.fut_cols)}")
    print(f"State features: {len(bundle.state_cols)}")
    print(f"Targets: {bundle.target_cols}")
    return df_train, df_val, df_test, bundle


def run_pipeline(data_dir: Path,
                 out_dir: Path,
                 hp: Dict[str, int | float],
                 scenarios: Sequence[ScenarioConfig]) -> None:
    _run_ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = f"wind_forecasting_ScenarioTest_{_run_ts}"
    out_dir = out_dir / run_name
    af.ensure_dir(out_dir)
    af.ensure_dir(out_dir / "checkpoints")

    print(f"DATA_DIR: {data_dir}")
    print(f"OUT_DIR : {out_dir}")

    df_train, df_val, df_test, bundle = prepare_data(data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    models = train_model_per_horizon(bundle, df_train, df_val, df_test, out_dir, hp, device)

    metrics_rows = []
    for pred_len, model in models.items():
        seq_len = af.get_seq_len(pred_len, int(hp["seq_len_factor"]))
        print("\n" + "-" * 70)
        print(f"Scenario evaluation | H={pred_len} | seq_len={seq_len}")

        for scenario in scenarios:
            dl_test = build_test_scenario_loader(
                bundle, df_val, df_test, seq_len, pred_len,
                int(hp["batch_size"]), scenario
            )
            pred_power, true_power, pred_ratio = predict_scenario(
                model, dl_test, device, sample_stride=pred_len
            )
            if pred_power.size == 0:
                raise RuntimeError(f"No predictions collected for H={pred_len}, scenario={scenario.name}")

            pred_path = out_dir / f"{scenario.name}_predictions_H{pred_len}.csv"
            save_scenario_prediction_table(pred_power, true_power, pred_ratio, bundle.target_cols, pred_path)

            for ti, target_col in enumerate(bundle.target_cols):
                m = af.compute_metrics(pred_power, true_power, ti)
                metrics_rows.append({
                    "scenario": scenario.name,
                    "horizon": pred_len,
                    "target": target_col,
                    **m,
                })
                print(
                    f"  [{scenario.name}] {target_col}: "
                    f"MAE={m['MAE']:.2f} | RMSE={m['RMSE']:.2f} | "
                    f"nMAE={m['nMAE']:.4f} | nRMSE={m['nRMSE']:.4f} | "
                    f"R2={m['R2']:.3f} | MAPE={m['MAPE_pct']:.2f}%"
                )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(out_dir / "scenario_metrics_summary.csv", index=False)

    # compact scenario comparison table averaged across turbines
    compact = (metrics_df
               .groupby(["scenario", "horizon"], as_index=False)[["MAE", "RMSE", "R2", "MAPE_pct"]]
               .mean()
               .sort_values(["horizon", "scenario"]))
    compact.to_csv(out_dir / "scenario_metrics_compact.csv", index=False)

    print("\nSaved summary:")
    print(out_dir / "scenario_metrics_summary.csv")
    print(out_dir / "scenario_metrics_compact.csv")


def parse_args() -> argparse.Namespace:
    default_data_dir = Path(__file__).resolve().parent
    default_out_dir = default_data_dir / "results"

    parser = argparse.ArgumentParser(description="Scenario evaluation for the accuracy-first weather+SoH wind forecaster.")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir,
                        help="Directory containing data_forecasting_T01.xlsx etc.")
    parser.add_argument("--out-dir", type=Path, default=default_out_dir,
                        help="Directory to save histories, checkpoints, and scenario metrics.")
    parser.add_argument("--lag-steps", type=str, default="3,6,12",
                        help="Comma-separated stale-weather lag steps, e.g. '3,6,12'.")
    parser.add_argument("--lead-steps", type=str, default="",
                        help="Comma-separated future-shift steps for non-causal sensitivity, e.g. '3'.")
    parser.add_argument("--epochs", type=int, default=int(af.DEFAULT_HP["epochs"]))
    parser.add_argument("--batch-size", type=int, default=int(af.DEFAULT_HP["batch_size"]))
    parser.add_argument("--lr", type=float, default=float(af.DEFAULT_HP["lr"]))
    parser.add_argument("--weight-decay", type=float, default=float(af.DEFAULT_HP["weight_decay"]))
    parser.add_argument("--patience", type=int, default=int(af.DEFAULT_HP["patience"]))
    parser.add_argument("--seq-len-factor", type=int, default=int(af.DEFAULT_HP["seq_len_factor"]))
    parser.add_argument("--cont-hidden", type=int, default=int(af.DEFAULT_HP["cont_hidden"]))
    parser.add_argument("--state-hidden", type=int, default=int(af.DEFAULT_HP["state_hidden"]))
    parser.add_argument("--fut-hidden", type=int, default=int(af.DEFAULT_HP["fut_hidden"]))
    parser.add_argument("--fusion-hidden", type=int, default=int(af.DEFAULT_HP["fusion_hidden"]))
    parser.add_argument("--dropout", type=float, default=float(af.DEFAULT_HP["dropout"]))
    parser.add_argument("--ratio-loss-w", type=float, default=float(af.DEFAULT_HP["ratio_loss_w"]))
    parser.add_argument("--power-loss-w", type=float, default=float(af.DEFAULT_HP["power_loss_w"]))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    af.set_seed(af.SEED)

    hp = dict(
        seq_len_factor=args.seq_len_factor,
        cont_hidden=args.cont_hidden,
        state_hidden=args.state_hidden,
        fut_hidden=args.fut_hidden,
        fusion_hidden=args.fusion_hidden,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        ratio_loss_w=args.ratio_loss_w,
        power_loss_w=args.power_loss_w,
    )

    scenarios = default_scenarios(
        lag_steps=parse_int_list(args.lag_steps),
        lead_steps=parse_int_list(args.lead_steps),
    )

    print("Scenarios:", ", ".join(s.name for s in scenarios))
    run_pipeline(args.data_dir, args.out_dir, hp, scenarios)


if __name__ == "__main__":
    main()
