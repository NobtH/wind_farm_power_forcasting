#!/usr/bin/env python3
"""
Corrected copy of src/weather_soh_power_2.py. Architecture, features and
hyper-parameters are unchanged; the data handling is not:

1. Data come from prepare_data.py (left join), so SCADA rows are kept when the
   met mast is silent.
2. The validity mask is taken from the target BEFORE gaps are filled. Filled
   targets never enter a loss or a metric.
3. Train = 2016, validation = Jan-Jun 2017, test = Jul-Dec 2017, assigned by the
   time of the TARGET steps, so no target is shared between splits. (The look-back
   of the first windows of a split may reach into the previous one.)
4. Normal-behaviour (SoH) models are fitted without +-10 days around each logged
   failure of the same turbine, and only on measured symptom values.
5. Gaps are forward-filled over the whole series, never back-filled from the future
   (except at the very start of 2016).
6. Variant "no_soh" removes the condition branch and PeerMeanSOH; an isotonic power
   curve on future wind speed is scored on the same points as a reference.

Future covariates are measured values (oracle weather), as in the paper.

    python fixed/prepare_data.py
    python fixed/weather_soh_power_fixed.py --horizons 36 144 --variants full no_soh --seeds 42 0 1
"""
from __future__ import annotations

import argparse
import math
import random
import time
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Configuration
# =============================================================================
SEED = 42
TURBINES = ["T01", "T06", "T07", "T11"]
TARGET = "Grd_Prod_Pwr_Avg"
TIME_COL = "timestamp"
EPS = 1e-6
RATED_CAPACITY_KW = 2000.0  # maximum of the measured power; was 1500

WEATHER_COLS = [
    "Amb_WindSpeed_Avg",
    "Amb_WindSpeed_Est_Avg",
    "Amb_WindSpeed_Std",
    "Amb_Temp_Avg",
    "Amb_WindDir_Relative_Avg",
    "Amb_WindDir_Abs_Avg",
    "Nac_Direction_Avg"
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
    # "PeerMeanPossiblePower",
    "PeerMeanWind",
]

FAILURE_LOG = Path(__file__).resolve().parents[1] / "data" / "failure_data" / "merged_htw_failures_no_T09.csv"
FAILURE_WINDOW = pd.Timedelta(days=10)
MIN_COVERAGE = 0.8   # train/val windows need this share of measured targets in look-back and horizon
VAL_STRIDE = 6       # validation windows start every hour

PRED_LENS = [36, 144, 720, 2016]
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


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def wrap_angle_deg(x: pd.Series) -> pd.Series:
    return ((x + 180.0) % 360.0) - 180.0


def load_turbine(data_dir: Path, turbine_id: str) -> pd.DataFrame:
    df = pd.read_pickle(data_dir / f"{turbine_id}.pkl").rename(columns={"Timestamp": TIME_COL})
    df = df[[TIME_COL] + [c for c in COLS_TO_LOAD if c in df.columns]].copy()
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
    cols = []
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

    out = []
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


def failure_free(ts: pd.Series, turbine_id: str) -> np.ndarray:
    """True where ts is more than FAILURE_WINDOW away from every logged failure of the turbine."""
    log = pd.read_csv(FAILURE_LOG)
    ok = np.ones(len(ts), dtype=bool)
    for t in pd.to_datetime(log.loc[log["Turbine_ID"] == turbine_id, "Timestamp"], utc=True).dt.tz_localize(None):
        ok &= ((ts - t).abs() > FAILURE_WINDOW).to_numpy()
    return ok


def add_condition_and_residuals(raw: pd.DataFrame, df: pd.DataFrame, train: np.ndarray) -> pd.DataFrame:
    """raw: measured values with gaps; df: the same table forward-filled; train: rows of 2016."""
    for t in TURBINES:
        feature_cols = get_baseline_feature_cols(df, t)
        fit_rows = train & failure_free(df[TIME_COL], t)
        models = {}
        for s in ALL_SYMPTOM_COLS:
            col = f"{t}_{s}"
            if col in df.columns:
                rows = fit_rows & raw[col].notna().to_numpy()
                models[col] = SymptomBaselineModel().fit(df.loc[rows, feature_cols], df.loc[rows, col])
        df = add_latent_soh(add_component_scores(add_symptom_residuals(df, models, feature_cols), t), t)

        ws, pw = f"{t}_Amb_WindSpeed_Avg", f"{t}_{TARGET}"
        rows = train & raw[[ws, pw]].notna().all(axis=1).to_numpy()
        curve = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(df.loc[rows, ws], df.loc[rows, pw])
        df[f"{t}_CurvePower"] = curve.predict(df[ws])  # reference forecast, not a model input
        resid = (df[pw] - df[f"{t}_CurvePower"]) / RATED_CAPACITY_KW
        df[f"{t}_PowerCurve_Residual"] = resid
        df[f"{t}_ResidualRamp_1"] = resid.diff(1)
        df[f"{t}_ResidualRamp_6"] = resid.diff(6)
    return df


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


class RatioForecaster(nn.Module):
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
                                    num_layers=1, batch_first=True) if state_dim else None

        self.fut_proj = nn.Sequential(
            nn.Linear(fut_dim, fut_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        fusion_in = cont_hidden + (state_hidden if state_dim else 0) + fut_hidden
        self.head = nn.Sequential(
            nn.LayerNorm(fusion_in),
            nn.Linear(fusion_in, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, n_targets),
        )

    def forward(self, x_hist: torch.Tensor, x_state: torch.Tensor, x_fut: torch.Tensor) -> torch.Tensor:
        _, h_hist = self.hist_encoder(x_hist)
        context = h_hist[-1]
        if self.state_encoder is not None:
            context = torch.cat([context, self.state_encoder(x_state)[1][-1]], dim=-1)

        pred_len = x_fut.size(1)
        context_rep = context.unsqueeze(1).expand(-1, pred_len, -1)
        fut_z = self.fut_proj(x_fut)

        z = torch.cat([context_rep, fut_z], dim=-1)
        power_std = self.head(z)
        return power_std


def get_seq_len(pred_len: int, seq_len_factor: int) -> int:
    return min(max(seq_len_factor * pred_len, 144), 720)


@dataclass
class Data:
    time: pd.Series
    hist: pd.DataFrame      # standardised on 2016
    state: pd.DataFrame
    fut: pd.DataFrame
    y: np.ndarray           # standardised target, 0 where missing
    ok: np.ndarray          # True where the target was measured
    curve: np.ndarray       # standardised power-curve reference
    mean: np.ndarray
    scale: np.ndarray


def build_data(data_dir: Path) -> Data:
    raw = apply_make_features(merge_turbines(data_dir, TURBINES), TURBINES)
    train = (raw[TIME_COL].dt.year == 2016).to_numpy()
    targets = [f"{t}_{TARGET}" for t in TURBINES]
    ok = raw[targets].notna().to_numpy()                       # before any filling

    df = raw.ffill().bfill()
    df = add_peer_features(add_condition_and_residuals(raw, df, train), TURBINES).bfill()

    def block(suffixes: Sequence[str]) -> pd.DataFrame:
        cols = [f"{t}_{s}" for t in TURBINES for s in suffixes if f"{t}_{s}" in df.columns]
        sc = StandardScaler().fit(df.loc[train, cols].to_numpy())
        return pd.DataFrame(sc.transform(df[cols].to_numpy()).astype(np.float32), columns=cols)

    p = raw[targets].to_numpy()
    mean, scale = np.nanmean(p[train], axis=0), np.nanstd(p[train], axis=0)
    curve = (df[[f"{t}_CurvePower" for t in TURBINES]].to_numpy() - mean) / scale
    return Data(df[TIME_COL], block(HIST_CONT_SUFFIXES), block(SOH_FEATURE_SUFFIXES), block(FUTURE_KNOWN_SUFFIXES),
                np.where(ok, (p - mean) / scale, 0.0).astype(np.float32), ok, curve, mean, scale)


class Pace:
    """Keep a small machine responsive: after every `every` batches, rest for `rest` x the time just worked."""
    def __init__(self, rest: float, every: int = 25):
        self.rest, self.every, self.n, self.t = rest, every, 0, time.time()

    def step(self) -> None:
        self.n += 1
        if self.rest > 0 and self.n % self.every == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            time.sleep(self.rest * (time.time() - self.t))
            self.t = time.time()


def make_windows(d: Data, seq_len: int, pred_len: int) -> Dict[str, np.ndarray]:
    """Start index of every window, grouped by the period that contains ALL of its target steps."""
    n, w = len(d.time), seq_len + pred_len
    start = np.arange(n - w + 1)
    cum = np.vstack([np.zeros((1, d.ok.shape[1])), np.cumsum(d.ok, axis=0)])
    hist_cov = ((cum[start + seq_len] - cum[start]) / seq_len).min(axis=1)
    fut_cov = ((cum[start + w] - cum[start + seq_len]) / pred_len).min(axis=1)
    usable = (hist_cov >= MIN_COVERAGE) & (fut_cov >= MIN_COVERAGE)

    first, end = start + seq_len, start + w                    # target rows are [first, end)
    b1 = int(d.time.searchsorted(pd.Timestamp("2017-01-01")))
    b2 = int(d.time.searchsorted(pd.Timestamp("2017-07-01")))
    return {
        "train": start[usable & (end <= b1)],
        "val": start[usable & (first >= b1) & (end <= b2)][::VAL_STRIDE],
        "test": start[first >= b2][::pred_len],                # non-overlapping, nothing discarded
    }


def masked_smooth_l1(pred: torch.Tensor, true: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    return (F.smooth_l1_loss(pred, true, reduction="none") * ok).sum() / ok.sum().clamp(min=1)


def score(pred: np.ndarray, true: np.ndarray, ok: np.ndarray, scale: np.ndarray) -> pd.DataFrame:
    rows = []
    for k, t in enumerate(TURBINES):
        e = (pred[..., k] - true[..., k])[ok[..., k]].astype(float)
        mae, rmse = np.abs(e).mean(), math.sqrt((e ** 2).mean())
        rows.append(dict(turbine=t, MAE=mae, RMSE=rmse, MAE_kW=mae * scale[k], RMSE_kW=rmse * scale[k], n=len(e)))
    return pd.DataFrame(rows)


def run(d: Data, pred_len: int, variant: str, seed: int, hp: Dict, out_dir: Path, device: torch.device,
        rest: float = 0.0) -> pd.DataFrame:
    seq_len = get_seq_len(pred_len, hp["seq_len_factor"])
    win = make_windows(d, seq_len, pred_len)
    use_soh = variant == "full"
    hist = d.hist if use_soh else d.hist[[c for c in d.hist.columns if not c.endswith("PeerMeanSOH")]]

    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    H, S, X = to(hist.to_numpy()), to(d.state.to_numpy()), to(d.fut.to_numpy())
    Y, OK = to(d.y), to(d.ok.astype(np.float32))
    past = torch.arange(seq_len, device=device)
    ahead = torch.arange(seq_len, seq_len + pred_len, device=device)

    def batch(idx: torch.Tensor):
        i, j = idx[:, None] + past, idx[:, None] + ahead
        return (H[i], S[i] if use_soh else None, X[j]), Y[j], OK[j]

    set_seed(seed)
    model = RatioForecaster(H.shape[1], S.shape[1] if use_soh else 0, X.shape[1], len(TURBINES),
                            hp["cont_hidden"], hp["state_hidden"], hp["fut_hidden"], hp["fusion_hidden"],
                            hp["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    tr, va, te = (to(win[k]) for k in ("train", "val", "test"))
    bs, best, best_state, best_epoch, history, t0 = hp["batch_size"], np.inf, None, 0, [], time.time()
    pace = Pace(rest)

    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        perm, tr_loss, n_batch = tr[torch.randperm(len(tr), device=device)], 0.0, len(tr) // bs
        for k in range(n_batch):
            x, y, ok = batch(perm[k * bs:(k + 1) * bs])
            opt.zero_grad()
            loss = masked_smooth_l1(model(*x), y, ok)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.detach()
            pace.step()
        model.eval()
        num = den = 0.0
        with torch.no_grad():
            for idx in va.split(256):
                x, y, ok = batch(idx)
                num += masked_smooth_l1(model(*x), y, ok).item() * ok.sum().item()
                den += ok.sum().item()
                pace.step()
        val = num / den
        history.append(dict(epoch=epoch, train_loss=float(tr_loss) / n_batch, val_loss=val))
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= hp["patience"]:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(*batch(i)[0]).cpu() for i in te.split(64)]).numpy()

    rows = win["test"][:, None] + np.arange(seq_len, seq_len + pred_len)
    name = f"H{pred_len}_{variant}_s{seed}"
    pd.DataFrame(history).to_csv(out_dir / f"history_{name}.csv", index=False)
    torch.save(best_state, out_dir / f"model_{name}.pt")
    np.savez_compressed(out_dir / f"pred_{name}.npz", time=d.time.to_numpy()[rows], ok=d.ok[rows],
                        pred_kw=pred * d.scale + d.mean, true_kw=d.y[rows] * d.scale + d.mean)

    res = score(pred, d.y[rows], d.ok[rows], d.scale)
    res.insert(0, "horizon", pred_len); res.insert(1, "variant", variant); res.insert(2, "seed", seed)
    res["best_epoch"], res["epochs"], res["val_loss"] = best_epoch, epoch, best
    res["params"] = sum(p.numel() for p in model.parameters())
    res.to_csv(out_dir / f"metrics_{name}.csv", index=False)
    print(f"{name}: MAE {res.MAE.mean():.4f} RMSE {res.RMSE.mean():.4f} | best epoch {best_epoch}/{epoch} | "
          f"windows {len(tr)}/{len(va)}/{len(te)} | {time.time() - t0:.0f} s", flush=True)
    return res


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=here / "data")
    ap.add_argument("--out-dir", type=Path, default=here / "results")
    ap.add_argument("--horizons", type=int, nargs="+", default=PRED_LENS)
    ap.add_argument("--variants", nargs="+", default=["full", "no_soh"], choices=["full", "no_soh"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    ap.add_argument("--epochs", type=int, default=DEFAULT_HP["epochs"])
    ap.add_argument("--rest", type=float, default=0.0, help="idle time as a fraction of working time")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hp = {**DEFAULT_HP, "epochs": args.epochs}

    cache = args.data_dir / "features.pkl"                     # delete it after changing a feature
    if cache.exists():
        d = Data(**pd.read_pickle(cache))
    else:
        d = build_data(args.data_dir)
        pd.to_pickle(dict(vars(d)), cache)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for pred_len in args.horizons:
        L = get_seq_len(pred_len, hp["seq_len_factor"])
        rows = make_windows(d, L, pred_len)["test"][:, None] + np.arange(L, L + pred_len)
        ref = score(d.curve[rows], d.y[rows], d.ok[rows], d.scale)
        ref.insert(0, "horizon", pred_len); ref.insert(1, "variant", "power_curve"); ref.insert(2, "seed", -1)
        ref.to_csv(args.out_dir / f"metrics_H{pred_len}_power_curve.csv", index=False)
        print(f"H{pred_len} power curve: MAE {ref.MAE.mean():.4f} RMSE {ref.RMSE.mean():.4f}", flush=True)
        for seed in args.seeds:
            for variant in args.variants:
                if (args.out_dir / f"metrics_H{pred_len}_{variant}_s{seed}.csv").exists():
                    continue                               # finished earlier
                run(d, pred_len, variant, seed, hp, args.out_dir, device, args.rest)


if __name__ == "__main__":
    main()
