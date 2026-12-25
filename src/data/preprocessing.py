"""Data loading and preprocessing for wind turbine power forecasting."""

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm


def load_turbine(data_dir: str, turbine_id: str, features: List[str], target: str) -> pd.DataFrame:
    """Load one turbine's Excel file and prefix all columns with turbine_id."""
    path = os.path.join(data_dir, f"data_forecasting_{turbine_id}.xlsx")
    df = pd.read_excel(path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_localize(None)
    df = df.rename(columns={"Timestamp": "timestamp"})
    keep_cols = ["timestamp"] + features + [target]
    df = df[keep_cols]
    df.columns = [f"{turbine_id}_{c}" if c != "timestamp" else c for c in df.columns]
    return df


def load_all_turbines(
    data_dir: str,
    turbines: List[str],
    features: List[str],
    target: str,
) -> pd.DataFrame:
    """Load and left-join all turbines onto a complete 10-minute timeline."""
    dfs = [
        load_turbine(data_dir, t, features, target)
        for t in tqdm(turbines, desc="Loading turbines", unit="turbine")
    ]
    ts_min = min(d["timestamp"].min() for d in dfs)
    ts_max = max(d["timestamp"].max() for d in dfs)
    full_time = pd.DataFrame(
        {"timestamp": pd.date_range(start=ts_min, end=ts_max, freq="10min")}
    )
    df_all = full_time
    for d in tqdm(dfs, desc="Merging turbines", unit="turbine", leave=False):
        df_all = pd.merge(df_all, d, on="timestamp", how="left")
    return df_all.sort_values("timestamp").reset_index(drop=True)


def fill_missing(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Fill NaN values with forward-fill then backward-fill (per split only)."""
    df = df.copy()
    df[cols] = df[cols].ffill().bfill()
    return df


def split_and_scale(
    df_all: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict:
    """
    Chronological train / val / test split followed by StandardScaler fitting.

    Validity masks are computed *before* filling so that gap timesteps are
    excluded from sliding windows during training.

    Returns a dict with arrays, scalers, masks, DataFrames, and split sizes.
    """
    N = len(df_all)
    n_train = int(N * train_ratio)
    n_val = int(N * val_ratio)
    n_test = N - n_train - n_val

    df_train_raw = df_all.iloc[:n_train].copy().reset_index(drop=True)
    df_val_raw = df_all.iloc[n_train : n_train + n_val].copy().reset_index(drop=True)
    df_test_raw = df_all.iloc[n_train + n_val :].copy().reset_index(drop=True)

    # Validity mask: True where ALL 4 targets have real (non-imputed) data
    valid_mask_train = df_train_raw[target_cols].notna().all(axis=1).values
    valid_mask_val = df_val_raw[target_cols].notna().all(axis=1).values
    valid_mask_test = df_test_raw[target_cols].notna().all(axis=1).values

    # Fill NaN *after* computing masks to avoid leakage
    df_train = fill_missing(df_train_raw, feature_cols)
    df_val = fill_missing(df_val_raw, feature_cols)
    df_test = fill_missing(df_test_raw, feature_cols)

    # Fit scalers on training split only
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    scaler_X.fit(df_train[feature_cols].values)
    scaler_y.fit(df_train[target_cols].values)

    train_arr = scaler_X.transform(df_train[feature_cols].values).astype(np.float32)
    val_arr = scaler_X.transform(df_val[feature_cols].values).astype(np.float32)
    test_arr = scaler_X.transform(df_test[feature_cols].values).astype(np.float32)

    target_indices = [feature_cols.index(tc) for tc in target_cols]

    return {
        "df_train": df_train,
        "df_val": df_val,
        "df_test": df_test,
        "train_arr": train_arr,
        "val_arr": val_arr,
        "test_arr": test_arr,
        "valid_mask_train": valid_mask_train,
        "valid_mask_val": valid_mask_val,
        "valid_mask_test": valid_mask_test,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "target_indices": target_indices,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
    }


def print_split_summary(data: Dict, turbines: List[str], target: str) -> None:
    """Print a concise summary of the data splits and NaN statistics."""
    n_train = data["n_train"]
    n_val = data["n_val"]
    n_test = data["n_test"]
    vm_tr = data["valid_mask_train"]
    vm_va = data["valid_mask_val"]
    vm_te = data["valid_mask_test"]

    print(
        f"Total samples : {n_train + n_val + n_test}\n"
        f"  Train : {n_train}  ({vm_tr.sum()}/{n_train} valid, "
        f"{data['df_train']['timestamp'].min()} → {data['df_train']['timestamp'].max()})\n"
        f"  Val   : {n_val}  ({vm_va.sum()}/{n_val} valid, "
        f"{data['df_val']['timestamp'].min()} → {data['df_val']['timestamp'].max()})\n"
        f"  Test  : {n_test}  ({vm_te.sum()}/{n_test} valid, "
        f"{data['df_test']['timestamp'].min()} → {data['df_test']['timestamp'].max()})"
    )
    print(f"\nTarget indices in feature array : {data['target_indices']}")
