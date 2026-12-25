# Wind Power Forecasting with Latent SoH (Accuracy-first)

`weather_soh_power_2.py` is a pipeline for multi-horizon power forecasting of **4 wind turbines** (T01, T06, T07, T11). It combines weather, historical operation signals, a latent **State-of-Health (SoH)** index derived from symptom residuals, and future known covariates (oracle-mode for offline evaluation).

---

## 1. Quick start

```bash
pip install numpy pandas torch scikit-learn tqdm openpyxl

python weather_soh_power_2.py \
    --data-dir ./data \
    --out-dir  ./results_accuracy_first
```

Expected input files in `--data-dir`:

```
data_forecasting_T01.xlsx
data_forecasting_T06.xlsx
data_forecasting_T07.xlsx
data_forecasting_T11.xlsx
```

Each must have a `Timestamp` column (UTC) plus the weather / symptom / operating / production columns declared in `COLS_TO_LOAD`.

## 2. Task

Predict `Grd_Prod_Pwr_Avg` (kW) for all 4 turbines jointly at 4 horizons:

| Horizon (steps) | Real time (10 min / step) |
|---:|:---|
| 36 | ~6 h |
| 144 | ~24 h |
| 720 | ~5 days |
| 2016 | ~14 days |

## 3. Data split

Train = 2016, Val = first half of 2017, Test = second half of 2017. Sliding windows with any NaN target inside `seq_len + pred_len` are dropped (`HybridDataset`).

## 4. Outputs

```
results_accuracy_first/
├── checkpoints/model_H{36,144,720,2016}.pt
├── history_H*.csv         # train/val loss per epoch
├── predictions_H*.csv     # pred_kw vs true_kw per target
└── metrics_summary.csv    # MAE / RMSE / R² / MAPE per (horizon, turbine), raw and standardized
```

---

## 5. Model — in detail

The pipeline has **5 sequential stages**. The first four are classical feature engineering (not trained end-to-end); the fifth is a small neural network.

```
┌─────────────────────────────────────────────────────────────────┐
│ (1) Symptom baselines  →  residual z-score  →  stress            │
│ (2) Stress → latent SoH (fast/slow EWMA, slow damage, exp(-·))   │
│ (3) Power curve (isotonic) → PowerCurve_Residual                 │
│ (4) Peer features across the 4 turbines                          │
│ (5) RatioForecaster (GRU + GRU + MLP → Fusion MLP)               │
└─────────────────────────────────────────────────────────────────┘
```

### 5.1. Basic feature engineering

`apply_make_features` creates, per turbine (prefix `T01_`, `T06_`, ...):

**Calendar (cyclical encoding):** `HourSin/Cos` (24 h), `DOYSin/Cos` (365.25 d).

**Angles (sin/cos to avoid the 0°/360° discontinuity):**
`Amb_WindDir_Abs_Avg_sin/cos`, `Amb_WindDir_Relative_Avg_sin/cos`, `Nac_Direction_Avg_sin/cos`, and `YawError = wrap_angle_deg(Amb_WindDir_Abs_Avg − Nac_Direction_Avg)` → `YawError_sin/cos`.

**Rolling stats** on wind speed and ambient temperature: `*_roll6` (1 h mean), `*_roll36` (6 h mean).

**Ramps (first differences):** `PowerRamp_1`, `PowerRamp_6`, `WindRamp_1`, `WindRamp_6`, and — after stage 3 — `ResidualRamp_1`, `ResidualRamp_6`.

### 5.2. Stage 1 — Symptom baselines → stress

Each symptom (e.g. `Gen_Bear_Temp_Avg`) is modeled as a function of **operating context** (wind, ambient temperature, wind direction, RPMs, pitch…) by `SymptomBaselineModel`:

```python
Pipeline:
    SimpleImputer(strategy="median")
  → HistGradientBoostingRegressor(loss="squared_error",
                                  learning_rate=0.05,
                                  max_depth=5,
                                  max_iter=300)
```

For each symptom `y` after fitting on train:

1. Expected value: $\hat{y} = f(X_\text{context})$
2. Residual: $r = y - \hat{y}$
3. Z-score: $z = r / \sigma_r$ (σ from train residuals)
4. **Stress**: $s = \max(z, 0)$ — keep only the *abnormally hot* part; being cooler than expected is not stress

Intuition: if a bearing is hotter than what the operating context says it *should* be, stress > 0.

### 5.3. Stage 1 (cont.) — Component aggregation

Symptoms are grouped in `SYMPTOM_COLS`:

| Component | Members |
|---|---|
| `generator` | Gen_Bear_Temp, Gen_Phase1/2/3_Temp, Gen_SlipRing_Temp |
| `gear_hyd` | Gear_Oil_Temp, Gear_Bear_Temp, Hyd_Oil_Temp |
| `electrical` | Busbar, Inverter, Rotor-Inverter, VCP (Temp/Chokcoil/Wtr), HVTrafo 3-phase |
| `control` | Gen_RPM_Std, Rtr_RPM_Std, Blds_PitchAngle_Std |

For each component: `stress_<component> = mean(stress of its symptoms)`. Then average across the 4 components:

$$\text{stress\_fast\_raw} = \tfrac{1}{4}\sum_c \text{stress}_c$$

### 5.4. Stage 2 — Latent SoH (core idea)

This turns **instantaneous** stress into a **cumulative**, physically-motivated health index: the longer a turbine runs under high stress, the lower its health.

Three EWMA stages in `add_latent_soh`:

**(a) Fast filter (short-term stress)** with $\alpha_\text{fast} = 0.10$:

$$\text{fast}_t = \alpha_\text{fast}\,\text{stress\_fast\_raw}_t + (1 - \alpha_\text{fast})\,\text{fast}_{t-1}$$

Removes tick-level noise but keeps the "medium-term stress level".

**(b) Threshold + slow accumulation (damage):**

$$\text{excess}_t = \max(\text{fast}_t - \theta,\ 0),\quad \theta = 0.25$$

$$\text{damage\_slow}_t = \alpha_\text{slow}\,\text{excess}_t + (1 - \alpha_\text{slow})\,\text{damage\_slow}_{t-1},\quad \alpha_\text{slow} = 0.02$$

Only **above-threshold** stress accumulates — mimicking *faster wear under overload*. $\alpha_\text{slow}$ is small, so the effective time constant is ~1/0.02 = 50 steps; damage changes slowly, like real wear.

**(c) Map to SoH:**

$$\text{SOH}_t = \exp(-\text{damage\_slow}_t) \in (0,\ 1]$$

SoH = 1 → healthy; SoH → 0 → severe wear. The exponential form keeps it bounded and monotonically decreasing in cumulative damage.

**Output fields per turbine (7 total):** `stress_generator`, `stress_gear_hyd`, `stress_electrical`, `stress_control`, `stress_fast`, `damage_slow`, `SOH`. These become the **state features** for the network in stage 5.

> **Leakage note.** `fit_symptom_models` is fit on train only. `add_symptom_residuals` / `add_latent_soh` are then applied to the concatenated train/val/test frame. This is correct: the *statistical parameters* (`σ_r`, tree parameters) come from train only, and EWMA is causal in time.

### 5.5. Stage 3 — Power curve residual

For each turbine, `fit_power_curve_residuals` fits an **Isotonic Regression** (monotonically increasing) from `Amb_WindSpeed_Avg` to `Grd_Prod_Pwr_Avg` on train:

$$P_\text{expected}(v) = \text{IsotonicFit}(v \to P)$$

The residual is normalized by rated capacity (1500 kW):

$$\text{PowerCurve\_Residual}_t = \frac{P_t - P_\text{expected}(v_t)}{1500}$$

Meaning: **positive** → running *above* the average curve; **negative** → running *below* (possibly derated, yaw-misaligned, or degrading). This is a strong complement to SoH. `ResidualRamp_1/6` are derived afterwards.

### 5.6. Stage 4 — Peer features

For turbine $t$, the other three are peers. Peer means are computed for:

- `PeerMeanPower`, `PeerMeanWind`, `PeerMeanResidual`, `PeerMeanSOH`

If peers generate high power while this turbine is low → the issue is likely turbine-specific, not the wind field. This is a classic **noise-cancellation** mechanism across a wind farm.

### 5.7. Stage 5 — `RatioForecaster` architecture

Despite the name (legacy from an earlier ratio-based design described in the docstring), the current implementation predicts **standardized power directly** (see `compute_loss`). The input has **3 parallel streams**:

```
              ┌─────────────────────────────────────────┐
 x_hist ─────▶│  GRU (hist_encoder)                     │──▶ h_hist[-1]  (cont_hidden=96)
[B,L,hist_dim]│  input: hist_dim, hidden: 96            │
              └─────────────────────────────────────────┘
              ┌─────────────────────────────────────────┐
 x_state ────▶│  GRU (state_encoder)                    │──▶ h_state[-1] (state_hidden=48)
[B,L,state_d] │  input: state_dim, hidden: 48           │
              └─────────────────────────────────────────┘
              ┌─────────────────────────────────────────┐
 x_fut ──────▶│  MLP (fut_proj): Linear→GELU→Dropout    │──▶ fut_z       (fut_hidden=64)
[B,H,fut_dim] │                                          │    (keeps time axis)
              └─────────────────────────────────────────┘

                              ▼  concat
                  context_rep (expand L→H) ⊕ fut_z
                              ▼
              ┌─────────────────────────────────────────┐
              │  Fusion head:                           │
              │    LayerNorm                             │
              │    Linear(fusion_in → fusion_hidden=160) │
              │    GELU                                  │
              │    Dropout                               │
              │    Linear(160 → n_targets=4)             │
              └─────────────────────────────────────────┘
                              ▼
                    pred_power_std  [B, H, 4]
```

**The 3 feature groups feeding the 3 encoders:**

| Stream | Time span | Contents |
|---|---|---|
| `x_hist` (L past steps) | $t \in [T-L, T)$ | power lags, wind, temperature, residual, ramps, calendar, peer features (~38 cols × 4 turbines) — see `HIST_CONT_SUFFIXES` |
| `x_state` (L past steps) | $t \in [T-L, T)$ | **SoH block**: 7 fields × 4 turbines = 28 cols (stress, damage, SoH) |
| `x_fut` (H future steps) | $t \in [T, T+H)$ | *future known covariates*: future wind, temperature, calendar, peer wind — see `FUTURE_KNOWN_SUFFIXES` |

**Why split `x_hist` and `x_state`?**
- `x_hist` carries the dynamic signals (aerodynamics, grid load)
- `x_state` carries the **slow** signals (turbine health) and gets a narrower encoder (`state_hidden=48` < `cont_hidden=96`) to avoid overfitting to short-term fluctuations that are not characteristic of SoH

**How streams merge.** Each GRU returns only its last hidden state (a vector of size `cont_hidden` / `state_hidden`). They are concatenated into `context`, then **broadcast** (via `unsqueeze(1).expand(-1, H, -1)`) across every future step, and concatenated with `fut_z` (which keeps the time axis). The fusion head maps to `n_targets = 4` — standardized power for the 4 turbines at that step.

Every future timestep sees the same `context` (past is frozen at the forecast origin) but a **different `fut_z`** (its own future covariates).

**Size (defaults).** `cont_hidden=96`, `state_hidden=48`, `fut_hidden=64`, `fusion_hidden=160`, dropout 0.15. A single-layer GRU per stream. Roughly ~80k parameters — compact compared with Transformer-based forecasters.

### 5.8. Target standardization & loss

Targets for the 4 turbines are standardized by a `StandardScaler` fit on train:

$$y^{(\text{std})}_{t,k} = \frac{y_{t,k} - \mu_k}{\sigma_k},\quad k=1..4$$

The model outputs $\hat{y}^{(\text{std})}$ directly. Loss is **SmoothL1 (Huber) in standardized space**:

```python
power_loss = F.smooth_l1_loss(pred_power_std, true_power_std)
```

SmoothL1 is more robust to outliers (ramp / trip events) than MSE, but smoother near zero than MAE. Predictions are de-standardized for reporting: $\hat{y} = \hat{y}^{(\text{std})}\sigma + \mu$.

> **Dead-code note.** `compute_loss` has unreachable code after its first `return` (the `ratio_loss = ...` block, lines ~867–879). It is a leftover from the earlier *availability ratio* design. The current implementation predicts standardized power directly, so the `--ratio-loss-w` and `--power-loss-w` flags have **no effect** on the forward / backward pass and can be removed.

### 5.9. Training

- Optimizer: AdamW, `lr=3e-4`, `weight_decay=1e-3`
- Gradient clipping: `clip_grad_norm_(1.0)`
- Early stopping on val loss, `patience=8`
- Max 40 epochs, batch size 64, seed 42
- CUDA auto-detected

**Sequence length per horizon** (`get_seq_len`):

$$L = \min\bigl(\max(4H,\ 144),\ 720\bigr)$$

| H | L |
|---:|---:|
| 36 | 144 |
| 144 | 576 |
| 720 | 720 |
| 2016 | 720 |

Capped at 720 for memory and for a reasonable GRU horizon.

### 5.10. Window sampling & test evaluation

`HybridDataset` produces sliding windows `[s, s+L) → [s+L, s+L+H)` and keeps only those with **all target columns non-NaN** over the full window.

At test time, `evaluate` uses `sample_stride=pred_len` so only **non-overlapping** windows are collected — this prevents the same ground-truth point from being counted multiple times in the metrics.

### 5.11. "Oracle mode" — important caveat

In offline evaluation, `x_fut` contains **realized** future weather and calendar values. This is an *upper bound* on performance assuming perfect weather forecasts.

In a real deployment, `x_fut` must be replaced by a **NWP forecast** (ECMWF, GFS, …) available at decision time. Performance is expected to degrade noticeably at longer horizons (H = 720, 2016) in proportion to NWP error.

---

## 6. Feature groups at a glance

| Group | Source | Cols / turbine (approx.) | Encoder | Time span |
|---|---|---:|---|---|
| History continuous (`HIST_CONT_SUFFIXES`) | power lags, wind, temp, residual, ramps, calendar, peer | ~38 | GRU (hist) | past |
| State (`SOH_FEATURE_SUFFIXES`) | 4 component stresses + fast + damage + SOH | 7 | GRU (state) | past |
| Future known (`FUTURE_KNOWN_SUFFIXES`) | wind, temp, calendar, peer wind | ~19 | MLP (fut_proj) | future |

Total feature dim = columns × 4 turbines (each turbine contributes its own copy).

## 7. Default hyperparameters

| Param | Value | Role |
|---|---:|---|
| `seq_len_factor` | 4 | multiplier in `get_seq_len` |
| `cont_hidden` | 96 | history GRU hidden dim |
| `state_hidden` | 48 | state (SoH) GRU hidden dim |
| `fut_hidden` | 64 | `fut_proj` hidden dim |
| `fusion_hidden` | 160 | fusion MLP hidden dim |
| `dropout` | 0.15 | in `fut_proj` and head |
| `lr` | 3e-4 | AdamW |
| `weight_decay` | 1e-3 | L2 |
| `batch_size` | 64 | |
| `epochs` | 40 | |
| `patience` | 8 | early stopping |

## 8. Metrics

Per (horizon, turbine) in `metrics_summary.csv`:

- `MAE` (kW), `RMSE` (kW), `R²`, `MAPE_pct` — MAPE uses the mask `|true| ≥ 10 kW` for stability
- `MAE_std`, `RMSE_std`, `R2_std`, `MAPE_std_pct` — same metrics in standardized space (fair comparison across turbines with different scales)

## 9. Known limitations

1. **Oracle future covariates** — see §5.11; not representative of deployment.
2. **Dead code in `compute_loss`** — `--ratio-loss-w` / `--power-loss-w` are inert.
3. **Single-layer GRU** — simple and fast; consider 2-layer GRU / TCN / Transformer for long horizons.
4. **Val/test = halves of 2017** — short; seasonal bias possible. Consider block CV with more years.
5. **SoH is latent, no ground truth** — $\alpha_\text{fast}, \alpha_\text{slow}, \theta$ are hand-picked. SoH is effectively an auxiliary signal; the optimization target is still power loss.
6. **Rated capacity = 1500 kW hard-coded** — change `RATED_CAPACITY_KW` for other turbines.

## 10. Reproducibility

```bash
# Default
python weather_soh_power_2.py --data-dir ./data --out-dir ./results_accuracy_first

# Quick smoke test
python weather_soh_power_2.py --epochs 5 --patience 3

# Larger network
python weather_soh_power_2.py \
    --cont-hidden 128 --state-hidden 64 \
    --fusion-hidden 256 --dropout 0.2
```
