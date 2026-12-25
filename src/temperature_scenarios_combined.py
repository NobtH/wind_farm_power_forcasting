#!/usr/bin/env python3
"""
Self-contained direct-power wind/SoH model with deterministic temperature scenarios.

What this script does
---------------------
1) Builds a no-future-possible-power forecasting model.
2) Trains on 2016, validates on early 2017, tests on late 2017.
3) Runs deterministic temperature scenarios by shifting future temperature inputs.
4) Saves scenario-wise prediction files and a summary metrics file.

Default horizons
----------------
36, 144, 720, 2016 steps

Default temperature scenarios
-----------------------------
-3, -2, -1, 0, +1, +2, +3 deg C

Run examples
------------
CUDA, all horizons:
    py -3.14 temperature_scenarios_combined.py --device cuda

Quick smoke test:
    py -3.14 temperature_scenarios_combined.py --device cuda --pred-lens 36 --epochs 5
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


# =============================================================================
# Configuration
# =============================================================================
SEED = 42
TURBINES = ["T01", "T06", "T07", "T11"]
TARGET = "Grd_Prod_Pwr_Avg"
TIME_COL = "timestamp"
EPS = 1e-6
RATED_CAPACITY_KW = 1500.0

WEATHER_COLS = [
    "Amb_WindSpeed_Avg",
    "Amb_WindSpeed_Est_Avg",
    "Amb_WindSpeed_Std",
    "Amb_Temp_Avg",
    "Amb_WindDir_Relative_Avg",
    "Amb_WindDir_Abs_Avg",
    "Nac_Direction_Avg",
]

SYMPTOM_COLS: Dict[str, List[str]] = {
    "generator": [
        "Gen_Bear_Temp_Avg",
        "Gen_Phase1_Temp_Avg",
        "Gen_Phase2_Temp_Avg",
        "Gen_Phase3_Temp_Avg",
        "Gen_SlipRing_Temp_Avg",
    ],
    "gear_hyd": [
        "Gear_Oil_Temp_Avg",
        "Gear_Bear_Temp_Avg",
        "Hyd_Oil_Temp_Avg",
    ],
    "electrical": [
        "Grd_Busbar_Temp_Avg",
        "Grd_InverterPhase1_Temp_Avg",
        "Grd_RtrInvPhase1_Temp_Avg",
        "Grd_RtrInvPhase2_Temp_Avg",
        "Grd_RtrInvPhase3_Temp_Avg",
        "Cont_VCP_Temp_Avg",
        "Cont_VCP_ChokcoilTemp_Avg",
        "Cont_VCP_WtrTemp_Avg",
        "HVTrafo_Phase1_Temp_Avg",
        "HVTrafo_Phase2_Temp_Avg",
        "HVTrafo_Phase3_Temp_Avg",
    ],
    "control": [
        "Gen_RPM_Std",
        "Rtr_RPM_Std",
        "Blds_PitchAngle_Std",
    ],
}

OPERATING_CONTEXT_COLS = [
    "Gen_RPM_Avg",
    "Rtr_RPM_Avg",
    "Blds_PitchAngle_Avg",
]

ALL_SYMPTOM_COLS = sorted({c for cols in SYMPTOM_COLS.values() for c in cols})
COLS_TO_LOAD = sorted(set(
    WEATHER_COLS
    + ALL_SYMPTOM_COLS
    + OPERATING_CONTEXT_COLS
    + [
        TARGET,
        "Prod_LatestAvg_TotActPwr",
        "Prod_LatestAvg_ActPwrGen1",
        "Grd_Prod_CurPhse1_Avg",
        "Grd_Prod_CurPhse2_Avg",
        "Grd_Prod_CurPhse3_Avg",
        "Gen_RPM_Avg",
        "Rtr_RPM_Avg",
        "Blds_PitchAngle_Avg",
    ]
))

SOH_FEATURE_SUFFIXES = [
    "stress_generator",
    "stress_gear_hyd",
    "stress_electrical",
    "stress_control",
    "stress_fast",
    "damage_slow",
    "SOH",
]

HIST_CONT_SUFFIXES = [
    TARGET,
    "Prod_LatestAvg_TotActPwr",
    "Prod_LatestAvg_ActPwrGen1",
    "Grd_Prod_CurPhse1_Avg",
    "Grd_Prod_CurPhse2_Avg",
    "Grd_Prod_CurPhse3_Avg",
    "PowerCurve_Residual",
    "Amb_WindSpeed_Avg",
    "Amb_WindSpeed_Est_Avg",
    "Amb_WindSpeed_Std",
    "Amb_Temp_Avg",
    "Gen_RPM_Avg",
    "Rtr_RPM_Avg",
    "Blds_PitchAngle_Avg",
    "Amb_WindDir_Abs_Avg_sin",
    "Amb_WindDir_Abs_Avg_cos",
    "Amb_WindDir_Relative_Avg_sin",
    "Amb_WindDir_Relative_Avg_cos",
    "Nac_Direction_Avg_sin",
    "Nac_Direction_Avg_cos",
    "YawError_sin",
    "YawError_cos",
    "Amb_WindSpeed_Avg_roll6",
    "Amb_WindSpeed_Avg_roll36",
    "Amb_Temp_Avg_roll6",
    "Amb_Temp_Avg_roll36",
    "HourSin",
    "HourCos",
    "DOYSin",
    "DOYCos",
    "PowerRamp_1",
    "PowerRamp_6",
    "WindRamp_1",
    "WindRamp_6",
    "ResidualRamp_1",
    "ResidualRamp_6",
    "PeerMeanPower",
    "PeerMeanWind",
    "PeerMeanResidual",
    "PeerMeanSOH",
]

FUTURE_KNOWN_SUFFIXES = [
    "Amb_WindSpeed_Avg",
    "Amb_WindSpeed_Est_Avg",
    "Amb_WindSpeed_Std",
    "Amb_Temp_Avg",
    "Amb_WindDir_Abs_Avg_sin",
    "Amb_WindDir_Abs_Avg_cos",
    "Amb_WindDir_Relative_Avg_sin",
    "Amb_WindDir_Relative_Avg_cos",
    "Nac_Direction_Avg_sin",
    "Nac_Direction_Avg_cos",
    "YawError_sin",
    "YawError_cos",
    "Amb_WindSpeed_Avg_roll6",
    "Amb_WindSpeed_Avg_roll36",
    "Amb_Temp_Avg_roll6",
    "Amb_Temp_Avg_roll36",
    "HourSin",
    "HourCos",
    "DOYSin",
    "DOYCos",
    "PeerMeanWind",
]

DEFAULT_PRED_LENS = [36, 144, 720, 2016]
DEFAULT_HP = dict(
    seq_len_factor=4,
    cont_hidden=96,
    state_hidden=48,
    fut_hidden=64,
    fusion_hidden=160,
    dropout=0.15,
    lr=3e-4,
    weight_decay=1e-3,
    batch_size=64,
    epochs=40,
    patience=8,
)


# =============================================================================
# Utilities
# =============================================================================
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def wrap_angle_deg(x: pd.Series) -> pd.Series:
    return ((x + 180.0) % 360.0) - 180.0


def parse_int_list(text: str) -> List[int]:
    text = text.strip()
    if not text:
        return []
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_float_list(text: str) -> List[float]:
    text = text.strip()
    if not text:
        return []
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def choose_device(device_arg: str) -> torch.device:
    device_arg = device_arg.lower()
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print("Requested CUDA but no GPU is available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


# =============================================================================
# Data loading and feature engineering
# =============================================================================
def load_turbine(data_dir: Path, turbine_id: str) -> pd.DataFrame:
    path = data_dir / f"data_forecasting_{turbine_id}.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    wanted = set(COLS_TO_LOAD)

    def _usecol(col_name: str) -> bool:
        return col_name == "Timestamp" or col_name in wanted

    df = pd.read_excel(path, usecols=_usecol)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_localize(None)
    df = df.rename(columns={"Timestamp": TIME_COL})

    keep = [TIME_COL] + [c for c in COLS_TO_LOAD if c in df.columns]
    df = df[keep].copy()
    df.columns = [f"{turbine_id}_{c}" if c != TIME_COL else c for c in df.columns]
    return df


def merge_turbines(data_dir: Path, turbines: Sequence[str]) -> pd.DataFrame:
    dfs = [load_turbine(data_dir, t) for t in turbines]
    ts_min = min(d[TIME_COL].min() for d in dfs)
    ts_max = max(d[TIME_COL].max() for d in dfs)
    full_time = pd.DataFrame({TIME_COL: pd.date_range(start=ts_min, end=ts_max, freq="10min")})

    df_all = full_time
    for d in dfs:
        df_all = pd.merge(df_all, d, on=TIME_COL, how="left")
    return df_all.sort_values(TIME_COL).reset_index(drop=True)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = df[TIME_COL]
    hour = ts.dt.hour + ts.dt.minute / 60.0
    doy = ts.dt.dayofyear + hour / 24.0
    df["HourSin"] = np.sin(2 * np.pi * hour / 24.0)
    df["HourCos"] = np.cos(2 * np.pi * hour / 24.0)
    df["DOYSin"] = np.sin(2 * np.pi * doy / 365.25)
    df["DOYCos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def apply_make_features(df: pd.DataFrame, turbines: Sequence[str]) -> pd.DataFrame:
    df = df.copy()
    df = add_calendar_features(df)

    for t in turbines:
        p = f"{t}_"

        abs_col = f"{p}Amb_WindDir_Abs_Avg"
        nac_col = f"{p}Nac_Direction_Avg"
        if abs_col in df.columns and nac_col in df.columns:
            df[f"{p}YawError"] = wrap_angle_deg(df[abs_col] - df[nac_col])

        for name in ["Amb_WindDir_Abs_Avg", "Amb_WindDir_Relative_Avg", "Nac_Direction_Avg", "YawError"]:
            col = f"{p}{name}"
            if col in df.columns:
                rad = np.deg2rad(df[col])
                df[f"{col}_sin"] = np.sin(rad)
                df[f"{col}_cos"] = np.cos(rad)

        for name in ["Amb_WindSpeed_Avg", "Amb_Temp_Avg"]:
            col = f"{p}{name}"
            if col in df.columns:
                df[f"{col}_roll6"] = df[col].rolling(6, min_periods=1).mean()
                df[f"{col}_roll36"] = df[col].rolling(36, min_periods=1).mean()

        ramp_pairs = [
            (TARGET, "PowerRamp"),
            ("Amb_WindSpeed_Avg", "WindRamp"),
        ]
        for src, out_name in ramp_pairs:
            col = f"{p}{src}"
            if col in df.columns:
                df[f"{p}{out_name}_1"] = df[col].diff(1)
                df[f"{p}{out_name}_6"] = df[col].diff(6)

    for t in turbines:
        p = f"{t}_"
        for src in ["HourSin", "HourCos", "DOYSin", "DOYCos"]:
            df[f"{p}{src}"] = df[src]

    return df


def split_by_year(df_all: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_train_raw = df_all[df_all[TIME_COL].dt.year == 2016].copy().reset_index(drop=True)
    df_2017_raw = df_all[df_all[TIME_COL].dt.year == 2017].copy().reset_index(drop=True)

    if df_train_raw.empty or df_2017_raw.empty:
        raise ValueError("Not enough data for Train=2016 and Val/Test=2017 split.")

    mid_2017 = len(df_2017_raw) // 2
    df_val_raw = df_2017_raw.iloc[:mid_2017].copy().reset_index(drop=True)
    df_test_raw = df_2017_raw.iloc[mid_2017:].copy().reset_index(drop=True)
    return df_train_raw, df_val_raw, df_test_raw


def fill_missing(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    df = df.copy()
    df[list(cols)] = df[list(cols)].ffill().bfill()
    return df


# =============================================================================
# Symptom / SoH construction
# =============================================================================
class SymptomBaselineModel:
    def __init__(self) -> None:
        self.model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=0.05,
                max_depth=5,
                max_iter=300,
                random_state=SEED,
            )),
        ])
        self.resid_std_: float = 1.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SymptomBaselineModel":
        mask = y.notna()
        if mask.sum() < 50:
            raise ValueError(f"Not enough rows to fit symptom model for {y.name}")
        self.model.fit(X.loc[mask], y.loc[mask])
        pred = self.model.predict(X.loc[mask])
        resid = y.loc[mask].to_numpy() - pred
        std = float(np.nanstd(resid))
        self.resid_std_ = std if std > 0 else 1.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def zscore(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        pred = self.predict(X)
        resid = y.to_numpy() - pred
        return resid / self.resid_std_


def get_baseline_feature_cols(df: pd.DataFrame, turbine_id: str) -> List[str]:
    p = f"{turbine_id}_"
    cols: List[str] = []
    for c in WEATHER_COLS + OPERATING_CONTEXT_COLS:
        col = f"{p}{c}"
        if col in df.columns:
            cols.append(col)

    derived_suffixes = [
        "YawError_sin",
        "YawError_cos",
        "Amb_WindDir_Abs_Avg_sin",
        "Amb_WindDir_Abs_Avg_cos",
        "Amb_WindDir_Relative_Avg_sin",
        "Amb_WindDir_Relative_Avg_cos",
        "Nac_Direction_Avg_sin",
        "Nac_Direction_Avg_cos",
        "Amb_WindSpeed_Avg_roll6",
        "Amb_WindSpeed_Avg_roll36",
        "Amb_Temp_Avg_roll6",
        "Amb_Temp_Avg_roll36",
    ]
    for suf in derived_suffixes:
        col = f"{p}{suf}"
        if col in df.columns:
            cols.append(col)

    out: List[str] = []
    for c in cols:
        if c not in out:
            out.append(c)
    return out


def fit_symptom_models(train_df: pd.DataFrame, turbine_id: str) -> Tuple[Dict[str, SymptomBaselineModel], List[str]]:
    feature_cols = get_baseline_feature_cols(train_df, turbine_id)
    p = f"{turbine_id}_"
    models: Dict[str, SymptomBaselineModel] = {}

    symptom_cols = [f"{p}{s}" for s in ALL_SYMPTOM_COLS if f"{p}{s}" in train_df.columns]
    for symptom in symptom_cols:
        models[symptom] = SymptomBaselineModel().fit(train_df[feature_cols], train_df[symptom])

    return models, feature_cols


def add_symptom_residuals(df: pd.DataFrame,
                          models: Dict[str, SymptomBaselineModel],
                          feature_cols: Sequence[str]) -> pd.DataFrame:
    df = df.copy()
    for symptom, model in models.items():
        pred = model.predict(df[list(feature_cols)])
        z = model.zscore(df[list(feature_cols)], df[symptom])
        df[f"{symptom}_expected"] = pred
        df[f"{symptom}_z"] = z
        df[f"{symptom}_stress"] = np.maximum(df[f"{symptom}_z"], 0.0)
    return df


def add_component_scores(df: pd.DataFrame, turbine_id: str) -> pd.DataFrame:
    df = df.copy()
    p = f"{turbine_id}_"

    for comp, symptoms in SYMPTOM_COLS.items():
        stress_cols = [f"{p}{s}_stress" for s in symptoms if f"{p}{s}_stress" in df.columns]
        out_col = f"{p}stress_{comp}"
        df[out_col] = df[stress_cols].mean(axis=1) if stress_cols else np.nan

    comp_cols = [f"{p}stress_{comp}" for comp in SYMPTOM_COLS.keys() if f"{p}stress_{comp}" in df.columns]
    df[f"{p}stress_fast_raw"] = df[comp_cols].mean(axis=1)
    return df


def ewma(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    prev = 0.0
    for i, val in enumerate(np.nan_to_num(x, nan=0.0)):
        prev = alpha * val + (1.0 - alpha) * prev
        out[i] = prev
    return out


def add_latent_soh(df: pd.DataFrame,
                   turbine_id: str,
                   alpha_fast: float = 0.10,
                   alpha_slow: float = 0.02,
                   stress_threshold: float = 0.25) -> pd.DataFrame:
    df = df.copy()
    p = f"{turbine_id}_"
    fast = ewma(df[f"{p}stress_fast_raw"].to_numpy(), alpha_fast)
    excess = np.maximum(fast - stress_threshold, 0.0)
    slow_damage = ewma(excess, alpha_slow)
    soh = np.exp(-slow_damage)

    df[f"{p}stress_fast"] = fast
    df[f"{p}damage_slow"] = slow_damage
    df[f"{p}SOH"] = soh
    return df


def build_soh_features(df_train: pd.DataFrame,
                       df_val: pd.DataFrame,
                       df_test: pd.DataFrame,
                       turbines: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df_train.copy()
    val = df_val.copy()
    test = df_test.copy()

    train["_split"] = "train"
    val["_split"] = "val"
    test["_split"] = "test"
    all_df = pd.concat([train, val, test], axis=0, ignore_index=True)

    for t in turbines:
        models, feature_cols = fit_symptom_models(train, t)
        all_df = add_symptom_residuals(all_df, models, feature_cols)
        all_df = add_component_scores(all_df, t)
        all_df = add_latent_soh(all_df, t)

    train_out = all_df[all_df["_split"] == "train"].drop(columns=["_split"]).reset_index(drop=True)
    val_out = all_df[all_df["_split"] == "val"].drop(columns=["_split"]).reset_index(drop=True)
    test_out = all_df[all_df["_split"] == "test"].drop(columns=["_split"]).reset_index(drop=True)
    return train_out, val_out, test_out


def fit_power_curve_residuals(df_train: pd.DataFrame,
                              df_val: pd.DataFrame,
                              df_test: pd.DataFrame,
                              turbines: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df_train.copy()
    val = df_val.copy()
    test = df_test.copy()

    for t in turbines:
        ws_col = f"{t}_Amb_WindSpeed_Avg"
        pwr_col = f"{t}_{TARGET}"
        out_col = f"{t}_PowerCurve_Residual"

        mask = train[[ws_col, pwr_col]].notna().all(axis=1)
        ws = train.loc[mask, ws_col].values
        pwr = train.loc[mask, pwr_col].values
        if len(ws) < 50:
            train[out_col] = 0.0
            val[out_col] = 0.0
            test[out_col] = 0.0
            continue

        ir = IsotonicRegression(increasing=True, out_of_bounds="clip")
        ir.fit(ws, pwr)

        for df_sp in [train, val, test]:
            ws_vals = df_sp[ws_col].fillna(df_sp[ws_col].median()).values
            pwr_vals = df_sp[pwr_col].fillna(0.0).values
            expected = ir.predict(ws_vals)
            df_sp[out_col] = (pwr_vals - expected) / RATED_CAPACITY_KW

        for df_sp in [train, val, test]:
            df_sp[f"{t}_ResidualRamp_1"] = df_sp[out_col].diff(1)
            df_sp[f"{t}_ResidualRamp_6"] = df_sp[out_col].diff(6)

    return train, val, test


def add_peer_features(df: pd.DataFrame, turbines: Sequence[str]) -> pd.DataFrame:
    df = df.copy()

    for t in turbines:
        peers = [o for o in turbines if o != t]
        p = f"{t}_"

        peer_map = {
            f"{p}PeerMeanPower": [f"{o}_{TARGET}" for o in peers],
            f"{p}PeerMeanWind": [f"{o}_Amb_WindSpeed_Avg" for o in peers],
            f"{p}PeerMeanResidual": [f"{o}_PowerCurve_Residual" for o in peers],
            f"{p}PeerMeanSOH": [f"{o}_SOH" for o in peers],
        }

        for out_col, cols in peer_map.items():
            cols = [c for c in cols if c in df.columns]
            if cols:
                df[out_col] = df[cols].mean(axis=1)

    return df


# =============================================================================
# Arrays, datasets, model
# =============================================================================
@dataclass
class ArrayBundle:
    hist_arr_train: np.ndarray
    hist_arr_val: np.ndarray
    hist_arr_test: np.ndarray
    state_arr_train: np.ndarray
    state_arr_val: np.ndarray
    state_arr_test: np.ndarray
    fut_arr_train: np.ndarray
    fut_arr_val: np.ndarray
    fut_arr_test: np.ndarray
    power_arr_train: np.ndarray
    power_arr_val: np.ndarray
    power_arr_test: np.ndarray
    target_cols: List[str]
    hist_cols: List[str]
    fut_cols: List[str]
    state_cols: List[str]
    hist_scaler: StandardScaler
    fut_scaler: StandardScaler
    state_scaler: StandardScaler
    power_y_scaler: StandardScaler
    power_y_mean: np.ndarray
    power_y_scale: np.ndarray
    valid_mask_train: np.ndarray
    valid_mask_val: np.ndarray
    valid_mask_test: np.ndarray
    hist_dim: int
    fut_dim: int
    state_dim: int
    n_targets: int


def build_arrays(df_train: pd.DataFrame,
                 df_val: pd.DataFrame,
                 df_test: pd.DataFrame,
                 turbines: Sequence[str]) -> ArrayBundle:
    target_cols = [f"{t}_{TARGET}" for t in turbines]

    hist_cols: List[str] = []
    fut_cols: List[str] = []
    state_cols: List[str] = []

    for t in turbines:
        p = f"{t}_"
        for suf in HIST_CONT_SUFFIXES:
            col = f"{p}{suf}"
            if col in df_train.columns:
                hist_cols.append(col)
        for suf in FUTURE_KNOWN_SUFFIXES:
            col = f"{p}{suf}"
            if col in df_train.columns:
                fut_cols.append(col)
        for suf in SOH_FEATURE_SUFFIXES:
            col = f"{p}{suf}"
            if col in df_train.columns:
                state_cols.append(col)

    hist_cols = list(dict.fromkeys(hist_cols))
    fut_cols = list(dict.fromkeys(fut_cols))
    state_cols = list(dict.fromkeys(state_cols))

    hist_scaler = StandardScaler()
    fut_scaler = StandardScaler()
    state_scaler = StandardScaler()
    power_y_scaler = StandardScaler()

    hist_scaler.fit(df_train[hist_cols].values)
    fut_scaler.fit(df_train[fut_cols].values)
    state_scaler.fit(df_train[state_cols].values)
    power_y_scaler.fit(df_train[target_cols].values)

    power_y_mean = power_y_scaler.mean_.astype(np.float32)
    power_y_scale = np.where(power_y_scaler.scale_ > 0, power_y_scaler.scale_, 1.0).astype(np.float32)

    hist_arr_train = hist_scaler.transform(df_train[hist_cols].values).astype(np.float32)
    hist_arr_val = hist_scaler.transform(df_val[hist_cols].values).astype(np.float32)
    hist_arr_test = hist_scaler.transform(df_test[hist_cols].values).astype(np.float32)

    fut_arr_train = fut_scaler.transform(df_train[fut_cols].values).astype(np.float32)
    fut_arr_val = fut_scaler.transform(df_val[fut_cols].values).astype(np.float32)
    fut_arr_test = fut_scaler.transform(df_test[fut_cols].values).astype(np.float32)

    state_arr_train = state_scaler.transform(df_train[state_cols].values).astype(np.float32)
    state_arr_val = state_scaler.transform(df_val[state_cols].values).astype(np.float32)
    state_arr_test = state_scaler.transform(df_test[state_cols].values).astype(np.float32)

    power_arr_train = df_train[target_cols].values.astype(np.float32)
    power_arr_val = df_val[target_cols].values.astype(np.float32)
    power_arr_test = df_test[target_cols].values.astype(np.float32)

    valid_mask_train = df_train[target_cols].notna().all(axis=1).values
    valid_mask_val = df_val[target_cols].notna().all(axis=1).values
    valid_mask_test = df_test[target_cols].notna().all(axis=1).values

    return ArrayBundle(
        hist_arr_train=hist_arr_train,
        hist_arr_val=hist_arr_val,
        hist_arr_test=hist_arr_test,
        state_arr_train=state_arr_train,
        state_arr_val=state_arr_val,
        state_arr_test=state_arr_test,
        fut_arr_train=fut_arr_train,
        fut_arr_val=fut_arr_val,
        fut_arr_test=fut_arr_test,
        power_arr_train=power_arr_train,
        power_arr_val=power_arr_val,
        power_arr_test=power_arr_test,
        target_cols=target_cols,
        hist_cols=hist_cols,
        fut_cols=fut_cols,
        state_cols=state_cols,
        hist_scaler=hist_scaler,
        fut_scaler=fut_scaler,
        state_scaler=state_scaler,
        power_y_scaler=power_y_scaler,
        power_y_mean=power_y_mean,
        power_y_scale=power_y_scale,
        valid_mask_train=valid_mask_train,
        valid_mask_val=valid_mask_val,
        valid_mask_test=valid_mask_test,
        hist_dim=len(hist_cols),
        fut_dim=len(fut_cols),
        state_dim=len(state_cols),
        n_targets=len(target_cols),
    )


class HybridDataset(Dataset):
    def __init__(self,
                 hist_arr: np.ndarray,
                 state_arr: np.ndarray,
                 fut_arr: np.ndarray,
                 power_arr: np.ndarray,
                 seq_len: int,
                 pred_len: int,
                 valid_mask: np.ndarray | None = None):
        self.hist_arr = hist_arr
        self.state_arr = state_arr
        self.fut_arr = fut_arr
        self.power_arr = power_arr
        self.seq_len = seq_len
        self.pred_len = pred_len

        win_len = seq_len + pred_len
        if valid_mask is not None:
            invalid = (~valid_mask).astype(np.int32)
            cum = np.concatenate([[0], np.cumsum(invalid)])
            n_windows = len(hist_arr) - win_len + 1
            if n_windows > 0:
                n_inv = cum[win_len:win_len + n_windows] - cum[:n_windows]
                self.valid_indices = np.where(n_inv == 0)[0]
            else:
                self.valid_indices = np.array([], dtype=np.int64)
        else:
            n_windows = max(0, len(hist_arr) - win_len + 1)
            self.valid_indices = np.arange(n_windows)

        self.total = len(self.valid_indices)

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int):
        start = int(self.valid_indices[idx])
        s = start
        e = start + self.seq_len
        f = e + self.pred_len

        x_hist = self.hist_arr[s:e]
        x_state = self.state_arr[s:e]
        x_fut = self.fut_arr[e:f]
        y_power = self.power_arr[e:f]

        return (
            torch.from_numpy(x_hist),
            torch.from_numpy(x_state),
            torch.from_numpy(x_fut),
            torch.from_numpy(y_power),
        )


class PowerForecaster(nn.Module):
    def __init__(self,
                 hist_dim: int,
                 state_dim: int,
                 fut_dim: int,
                 n_targets: int,
                 cont_hidden: int = 96,
                 state_hidden: int = 48,
                 fut_hidden: int = 64,
                 fusion_hidden: int = 160,
                 dropout: float = 0.15):
        super().__init__()
        self.n_targets = n_targets

        self.hist_encoder = nn.GRU(input_size=hist_dim, hidden_size=cont_hidden,
                                   num_layers=1, batch_first=True)
        self.state_encoder = nn.GRU(input_size=state_dim, hidden_size=state_hidden,
                                    num_layers=1, batch_first=True)

        self.fut_proj = nn.Sequential(
            nn.Linear(fut_dim, fut_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        fusion_in = cont_hidden + state_hidden + fut_hidden
        self.head = nn.Sequential(
            nn.LayerNorm(fusion_in),
            nn.Linear(fusion_in, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, n_targets),
        )

    def forward(self, x_hist: torch.Tensor, x_state: torch.Tensor, x_fut: torch.Tensor) -> torch.Tensor:
        _, h_hist = self.hist_encoder(x_hist)
        _, h_state = self.state_encoder(x_state)
        context = torch.cat([h_hist[-1], h_state[-1]], dim=-1)

        pred_len = x_fut.size(1)
        context_rep = context.unsqueeze(1).expand(-1, pred_len, -1)
        fut_z = self.fut_proj(x_fut)

        z = torch.cat([context_rep, fut_z], dim=-1)
        power_std = self.head(z)
        return power_std


def get_seq_len(pred_len: int, seq_len_factor: int) -> int:
    return min(max(seq_len_factor * pred_len, 144), 720)


def build_loaders_real(bundle: ArrayBundle,
                       seq_len: int,
                       pred_len: int,
                       batch_size: int) -> Tuple[DataLoader, DataLoader, DataLoader]:
    ds_train = HybridDataset(
        bundle.hist_arr_train,
        bundle.state_arr_train,
        bundle.fut_arr_train,
        bundle.power_arr_train,
        seq_len,
        pred_len,
        valid_mask=bundle.valid_mask_train,
    )

    hist_2017 = np.concatenate([bundle.hist_arr_val, bundle.hist_arr_test], axis=0)
    state_2017 = np.concatenate([bundle.state_arr_val, bundle.state_arr_test], axis=0)
    fut_2017 = np.concatenate([bundle.fut_arr_val, bundle.fut_arr_test], axis=0)
    power_2017 = np.concatenate([bundle.power_arr_val, bundle.power_arr_test], axis=0)
    valid_2017 = np.concatenate([bundle.valid_mask_val, bundle.valid_mask_test])

    ds_2017 = HybridDataset(
        hist_2017, state_2017, fut_2017, power_2017,
        seq_len, pred_len, valid_mask=valid_2017
    )
    total_valid = len(ds_2017)
    half = total_valid // 2

    ds_val = HybridDataset(hist_2017, state_2017, fut_2017, power_2017, seq_len, pred_len)
    ds_val.valid_indices = ds_2017.valid_indices[:half]
    ds_val.total = half

    ds_test = HybridDataset(hist_2017, state_2017, fut_2017, power_2017, seq_len, pred_len)
    ds_test.valid_indices = ds_2017.valid_indices[half:]
    ds_test.total = total_valid - half

    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    return dl_train, dl_val, dl_test


# =============================================================================
# Training, evaluation, metrics
# =============================================================================
def compute_loss(pred_power_std: torch.Tensor,
                 true_power: torch.Tensor,
                 power_y_mean: torch.Tensor | None = None,
                 power_y_scale: torch.Tensor | None = None):
    if power_y_mean is None or power_y_scale is None:
        pred_power = pred_power_std
        power_loss = F.smooth_l1_loss(pred_power / RATED_CAPACITY_KW,
                                      true_power / RATED_CAPACITY_KW)
    else:
        mean = power_y_mean.view(1, 1, -1)
        scale = power_y_scale.view(1, 1, -1)
        true_power_std = (true_power - mean) / scale
        power_loss = F.smooth_l1_loss(pred_power_std, true_power_std)
        pred_power = pred_power_std * scale + mean

    return power_loss, power_loss.detach(), pred_power


def train_one_epoch(model: nn.Module,
                    loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    n_epochs: int,
                    power_y_mean: torch.Tensor | None = None,
                    power_y_scale: torch.Tensor | None = None) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_lp = 0.0

    pbar = tqdm(loader, desc=f"Train E{epoch:03d}/{n_epochs}", leave=False, unit="batch", dynamic_ncols=True)
    for x_hist, x_state, x_fut, y_power in pbar:
        x_hist = x_hist.to(device)
        x_state = x_state.to(device)
        x_fut = x_fut.to(device)
        y_power = y_power.to(device)

        optimizer.zero_grad()
        pred_power_std = model(x_hist, x_state, x_fut)
        loss, lp, _ = compute_loss(pred_power_std, y_power, power_y_mean, power_y_scale)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        bs = x_hist.size(0)
        total_loss += loss.item() * bs
        total_lp += lp.item() * bs
        pbar.set_postfix(total=f"{loss.item():.5f}", power=f"{lp.item():.5f}")

    n = max(1, len(loader.dataset))
    return total_loss / n, total_lp / n


@torch.no_grad()
def evaluate(model: nn.Module,
             loader: DataLoader,
             device: torch.device,
             collect_outputs: bool = False,
             sample_stride: int = 1,
             power_y_mean: torch.Tensor | None = None,
             power_y_scale: torch.Tensor | None = None):
    model.eval()
    total_loss = 0.0
    total_lp = 0.0
    sample_offset = 0
    sample_stride = max(1, int(sample_stride))
    all_pred_power, all_true_power = [], []

    for x_hist, x_state, x_fut, y_power in loader:
        x_hist = x_hist.to(device)
        x_state = x_state.to(device)
        x_fut = x_fut.to(device)
        y_power = y_power.to(device)

        pred_power_std = model(x_hist, x_state, x_fut)
        loss, lp, pred_power = compute_loss(pred_power_std, y_power, power_y_mean, power_y_scale)

        bs = x_hist.size(0)
        total_loss += loss.item() * bs
        total_lp += lp.item() * bs

        if collect_outputs:
            if sample_stride == 1:
                all_pred_power.append(pred_power.cpu().numpy())
                all_true_power.append(y_power.cpu().numpy())
            else:
                idx = np.arange(sample_offset, sample_offset + x_hist.size(0))
                keep_idx = np.flatnonzero((idx % sample_stride) == 0)
                if keep_idx.size > 0:
                    kt = torch.as_tensor(keep_idx, device=pred_power.device, dtype=torch.long)
                    all_pred_power.append(pred_power.index_select(0, kt).cpu().numpy())
                    all_true_power.append(y_power.index_select(0, kt).cpu().numpy())

        sample_offset += x_hist.size(0)

    n = max(1, len(loader.dataset))
    out = {
        "loss": total_loss / n,
        "power_loss": total_lp / n,
    }

    if not collect_outputs:
        return out, None, None

    pred_power = np.concatenate(all_pred_power, axis=0) if all_pred_power else np.empty((0,))
    true_power = np.concatenate(all_true_power, axis=0) if all_true_power else np.empty((0,))
    return out, pred_power, true_power


def compute_metrics_raw(pred_power: np.ndarray, true_power: np.ndarray, turbine_idx: int):
    p = pred_power[:, :, turbine_idx].ravel()
    t = true_power[:, :, turbine_idx].ravel()
    mae = mean_absolute_error(t, p)
    rmse = math.sqrt(mean_squared_error(t, p))
    r2 = r2_score(t, p)
    mask = np.abs(t) >= 10.0
    mape = float(np.mean(np.abs((t[mask] - p[mask]) / np.abs(t[mask]))) * 100) if mask.sum() > 0 else np.nan
    return dict(MAE=float(mae), RMSE=float(rmse), R2=float(r2), MAPE_pct=mape)


def compute_metrics_scaled(pred_power: np.ndarray,
                           true_power: np.ndarray,
                           turbine_idx: int,
                           power_y_mean: np.ndarray,
                           power_y_scale: np.ndarray):
    p = pred_power[:, :, turbine_idx].ravel()
    t = true_power[:, :, turbine_idx].ravel()
    mean = float(power_y_mean[turbine_idx])
    scale = float(power_y_scale[turbine_idx]) if float(power_y_scale[turbine_idx]) > 0 else 1.0
    p_std = (p - mean) / scale
    t_std = (t - mean) / scale
    mae = mean_absolute_error(t_std, p_std)
    rmse = math.sqrt(mean_squared_error(t_std, p_std))
    r2 = r2_score(t_std, p_std)
    mask = np.abs(t_std) >= (10.0 / scale)
    mape = float(np.mean(np.abs((t_std[mask] - p_std[mask]) / np.abs(t_std[mask]))) * 100) if mask.sum() > 0 else np.nan
    return dict(MAE_std=float(mae), RMSE_std=float(rmse), R2_std=float(r2), MAPE_std_pct=mape)


def compute_metrics(pred_power: np.ndarray,
                    true_power: np.ndarray,
                    turbine_idx: int,
                    power_y_mean: np.ndarray | None = None,
                    power_y_scale: np.ndarray | None = None):
    out = compute_metrics_raw(pred_power, true_power, turbine_idx)
    if power_y_mean is not None and power_y_scale is not None:
        out.update(compute_metrics_scaled(pred_power, true_power, turbine_idx, power_y_mean, power_y_scale))
    return out


def save_prediction_table(pred_power: np.ndarray,
                          true_power: np.ndarray,
                          target_cols: Sequence[str],
                          out_path: Path) -> None:
    rows = []
    for ti, target_col in enumerate(target_cols):
        rows.append(pd.DataFrame({
            "target": target_col,
            "pred_kw": pred_power[:, :, ti].ravel(),
            "true_kw": true_power[:, :, ti].ravel(),
        }))
    pd.concat(rows, ignore_index=True).to_csv(out_path, index=False)


# =============================================================================
# Temperature scenarios
# =============================================================================
def temperature_feature_indices(fut_cols: Sequence[str]) -> Dict[str, List[int]]:
    return {
        "temp": [i for i, c in enumerate(fut_cols) if c.endswith("Amb_Temp_Avg")],
        "temp_roll6": [i for i, c in enumerate(fut_cols) if c.endswith("Amb_Temp_Avg_roll6")],
        "temp_roll36": [i for i, c in enumerate(fut_cols) if c.endswith("Amb_Temp_Avg_roll36")],
    }


def apply_temperature_shift_scaled(x_fut_scaled: np.ndarray,
                                   fut_scaler: StandardScaler,
                                   fut_cols: Sequence[str],
                                   delta_temp_c: float) -> np.ndarray:
    x = x_fut_scaled.copy()
    idx = temperature_feature_indices(fut_cols)
    scale = fut_scaler.scale_.astype(np.float32)

    for key in ["temp", "temp_roll6", "temp_roll36"]:
        cols = idx[key]
        if cols:
            cols_arr = np.asarray(cols, dtype=np.int64)
            x[:, :, cols_arr] += delta_temp_c / scale[cols_arr].reshape(1, 1, -1)

    return x.astype(np.float32)


@torch.no_grad()
def evaluate_temperature_scenario(model: nn.Module,
                                  loader: DataLoader,
                                  fut_scaler: StandardScaler,
                                  fut_cols: Sequence[str],
                                  device: torch.device,
                                  delta_temp_c: float,
                                  sample_stride: int = 1,
                                  power_y_mean: torch.Tensor | None = None,
                                  power_y_scale: torch.Tensor | None = None):
    model.eval()
    sample_stride = max(1, int(sample_stride))
    sample_offset = 0
    all_pred, all_true = [], []

    for x_hist, x_state, x_fut, y_power in loader:
        x_hist = x_hist.to(device)
        x_state = x_state.to(device)

        x_fut_np = x_fut.numpy().astype(np.float32)
        x_fut_shifted = apply_temperature_shift_scaled(x_fut_np, fut_scaler, fut_cols, delta_temp_c)
        x_fut_t = torch.from_numpy(x_fut_shifted).to(device)
        y_power = y_power.to(device)

        pred_power_std = model(x_hist, x_state, x_fut_t)
        _, _, pred_power = compute_loss(pred_power_std, y_power, power_y_mean, power_y_scale)

        if sample_stride == 1:
            all_pred.append(pred_power.cpu().numpy())
            all_true.append(y_power.cpu().numpy())
        else:
            idx = np.arange(sample_offset, sample_offset + x_hist.size(0))
            keep_idx = np.flatnonzero((idx % sample_stride) == 0)
            if keep_idx.size > 0:
                kt = torch.as_tensor(keep_idx, device=pred_power.device, dtype=torch.long)
                all_pred.append(pred_power.index_select(0, kt).cpu().numpy())
                all_true.append(y_power.index_select(0, kt).cpu().numpy())

        sample_offset += x_hist.size(0)

    pred = np.concatenate(all_pred, axis=0) if all_pred else np.empty((0,))
    true = np.concatenate(all_true, axis=0) if all_true else np.empty((0,))
    return pred, true


# =============================================================================
# Main
# =============================================================================
def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Self-contained direct-power wind/SoH model with temperature scenarios."
    )
    parser.add_argument("--data-dir", type=Path, default=here,
                        help="Directory containing data_forecasting_T01.xlsx etc.")
    parser.add_argument("--out-dir", type=Path, default=here / "results_temperature_scenarios_combined",
                        help="Directory to save outputs.")
    parser.add_argument("--device", type=str, default="auto",
                        help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--temp-deltas", type=str, default="-3,-2,-1,0,1,2,3",
                        help="Comma-separated temperature shifts in deg C.")
    parser.add_argument("--pred-lens", type=str, default="36,144,720,2016",
                        help="Comma-separated horizons in steps.")
    parser.add_argument("--epochs", type=int, default=int(DEFAULT_HP["epochs"]))
    parser.add_argument("--batch-size", type=int, default=int(DEFAULT_HP["batch_size"]))
    parser.add_argument("--lr", type=float, default=float(DEFAULT_HP["lr"]))
    parser.add_argument("--weight-decay", type=float, default=float(DEFAULT_HP["weight_decay"]))
    parser.add_argument("--patience", type=int, default=int(DEFAULT_HP["patience"]))
    parser.add_argument("--seq-len-factor", type=int, default=int(DEFAULT_HP["seq_len_factor"]))
    parser.add_argument("--cont-hidden", type=int, default=int(DEFAULT_HP["cont_hidden"]))
    parser.add_argument("--state-hidden", type=int, default=int(DEFAULT_HP["state_hidden"]))
    parser.add_argument("--fut-hidden", type=int, default=int(DEFAULT_HP["fut_hidden"]))
    parser.add_argument("--fusion-hidden", type=int, default=int(DEFAULT_HP["fusion_hidden"]))
    parser.add_argument("--dropout", type=float, default=float(DEFAULT_HP["dropout"]))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    pred_lens = parse_int_list(args.pred_lens)
    if not pred_lens:
        pred_lens = DEFAULT_PRED_LENS
    temp_deltas = parse_float_list(args.temp_deltas)
    device = choose_device(args.device)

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
    )

    ensure_dir(args.out_dir)
    ensure_dir(args.out_dir / "checkpoints")

    print(f"DATA_DIR: {args.data_dir}")
    print(f"OUT_DIR : {args.out_dir}")
    print(f"Device  : {device}")
    print(f"Horizons: {pred_lens}")
    print(f"dT list : {temp_deltas}")

    df_all = merge_turbines(args.data_dir, TURBINES)
    df_all = apply_make_features(df_all, TURBINES)

    df_train_raw, df_val_raw, df_test_raw = split_by_year(df_all)
    feature_cols_raw = [c for c in df_all.columns if c != TIME_COL]

    df_train = fill_missing(df_train_raw, feature_cols_raw)
    df_val = fill_missing(df_val_raw, feature_cols_raw)
    df_test = fill_missing(df_test_raw, feature_cols_raw)

    print(f"Merged shape: {df_all.shape}")
    print(f"Train/Val/Test rows: {len(df_train)} / {len(df_val)} / {len(df_test)}")

    df_train, df_val, df_test = build_soh_features(df_train, df_val, df_test, TURBINES)
    df_train, df_val, df_test = fit_power_curve_residuals(df_train, df_val, df_test, TURBINES)

    df_train = add_peer_features(df_train, TURBINES)
    df_val = add_peer_features(df_val, TURBINES)
    df_test = add_peer_features(df_test, TURBINES)

    hist_like_cols = [c for c in df_train.columns if c != TIME_COL]
    df_train = fill_missing(df_train, hist_like_cols)
    df_val = fill_missing(df_val, hist_like_cols)
    df_test = fill_missing(df_test, hist_like_cols)

    bundle = build_arrays(df_train, df_val, df_test, TURBINES)

    print(f"History features: {len(bundle.hist_cols)}")
    print(f"Future known features: {len(bundle.fut_cols)}")
    print(f"State features: {len(bundle.state_cols)}")
    print(f"Targets: {bundle.target_cols}")

    power_y_mean_t = torch.tensor(bundle.power_y_mean, dtype=torch.float32, device=device)
    power_y_scale_t = torch.tensor(bundle.power_y_scale, dtype=torch.float32, device=device)

    summary_rows = []

    for pred_len in pred_lens:
        seq_len = get_seq_len(pred_len, int(hp["seq_len_factor"]))
        print("\n" + "=" * 72)
        print(f"Horizon H={pred_len} | seq_len={seq_len}")

        dl_train, dl_val, dl_test = build_loaders_real(
            bundle, seq_len, pred_len, int(hp["batch_size"])
        )

        model = PowerForecaster(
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

        for epoch in range(1, int(hp["epochs"]) + 1):
            tr_loss, tr_power = train_one_epoch(
                model, dl_train, optimizer, device, epoch, int(hp["epochs"]),
                power_y_mean_t, power_y_scale_t
            )
            val_out, _, _ = evaluate(
                model, dl_val, device,
                collect_outputs=False,
                power_y_mean=power_y_mean_t,
                power_y_scale=power_y_scale_t
            )

            vl_loss = val_out["loss"]
            if vl_loss < best_val_loss:
                best_val_loss = vl_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            print(
                f"Epoch {epoch:03d} | "
                f"train={tr_loss:.5f} (p={tr_power:.5f}) | "
                f"val={val_out['loss']:.5f} (p={val_out['power_loss']:.5f}) | "
                f"best={best_val_loss:.5f}"
            )

            if no_improve >= int(hp["patience"]):
                print(f"Early stopping at epoch {epoch}")
                break

        if best_state is None:
            raise RuntimeError(f"No best model stored for H={pred_len}")

        model.load_state_dict(best_state)
        torch.save(model.state_dict(), args.out_dir / "checkpoints" / f"temp_model_H{pred_len}.pt")

        # Baseline test output for the trained model
        base_out, base_pred, base_true = evaluate(
            model, dl_test, device,
            collect_outputs=True, sample_stride=pred_len,
            power_y_mean=power_y_mean_t, power_y_scale=power_y_scale_t
        )
        print(
            f"Baseline test loss (stride={pred_len}): "
            f"{base_out['loss']:.5f} | power={base_out['power_loss']:.5f}"
        )

        for dT in temp_deltas:
            pred_power, true_power = evaluate_temperature_scenario(
                model, dl_test, bundle.fut_scaler, bundle.fut_cols, device,
                delta_temp_c=dT, sample_stride=pred_len,
                power_y_mean=power_y_mean_t, power_y_scale=power_y_scale_t
            )

            scenario_name = f"dT_{dT:+.1f}C".replace(".", "p")
            save_prediction_table(
                pred_power, true_power, bundle.target_cols,
                args.out_dir / f"predictions_H{pred_len}_{scenario_name}.csv"
            )

            for ti, target_col in enumerate(bundle.target_cols):
                m = compute_metrics(pred_power, true_power, ti, bundle.power_y_mean, bundle.power_y_scale)
                summary_rows.append({
                    "horizon": pred_len,
                    "scenario": scenario_name,
                    "delta_temp_C": dT,
                    "target": target_col,
                    **m,
                })

                print(
                    f"  {scenario_name} | {target_col}: "
                    f"MAE={m['MAE']:.2f} | RMSE={m['RMSE']:.2f} | "
                    f"R2={m['R2']:.3f} | RMSE_std={m['RMSE_std']:.3f}"
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.out_dir / "temperature_scenario_metrics_summary.csv", index=False)
    print("\nSaved summary:")
    print(args.out_dir / "temperature_scenario_metrics_summary.csv")


if __name__ == "__main__":
    main()
