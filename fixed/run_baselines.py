#!/usr/bin/env python3
"""
Train the baselines on the corrected data, scored on the same test points as the proposed model.

Unchanged from the notebooks: architectures, the 12 history variables per turbine, look-back,
learning rate, Adam, MSE over all history variables, plateau scheduler, clipping to 0-2000 kW.
Changed:
  * data, gap handling, splits and test points come from weather_soh_power_fixed.py;
  * up to 40 epochs with a patience of 8, like the proposed model (was 10 and 3);
  * filled values carry no weight, and early stopping looks at power only;
  * with --weather same (default), the future-weather versions receive exactly the future
    covariates of the proposed model. --weather original restores the notebooks' three
    (wind speed, estimated wind speed, possible power).

A run that was interrupted continues from its last epoch; finished runs are skipped.

    python fixed/run_baselines.py --models TimeBase --modes hist fw --horizons 36 --seeds 42 --rest 0.5
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import baseline_models as bm
import weather_soh_power_fixed as ws

HISTORY = ["Prod_LatestAvg_TotActPwr", "Prod_LatestAvg_ActPwrGen1", "Grd_Prod_CurPhse1_Avg", "Grd_Prod_CurPhse3_Avg",
           "Grd_Prod_CurPhse2_Avg", "Grd_Prod_PsblePwr_Avg", "Gen_Phase1_Temp_Avg", "Gen_Phase2_Temp_Avg",
           "Gen_Phase3_Temp_Avg", "Amb_WindSpeed_Avg", "Amb_WindSpeed_Est_Avg", ws.TARGET]
ORIGINAL_WEATHER = ["Amb_WindSpeed_Avg", "Amb_WindSpeed_Est_Avg", "Grd_Prod_PsblePwr_Avg"]
MODELS = ["TimeBase", "TQNet", "iTransformer", "PMDformer", "LSTM"]
LR = dict(TimeBase=1e-3, LSTM=1e-3, TQNet=1e-4, iTransformer=1e-4, PMDformer=1e-4)
BATCH, EPOCHS, PATIENCE, LAMBDA_ORTH = 32, 40, 8, 0.1


def look_back(model: str, mode: str, pred_len: int) -> int:
    """As in the notebooks: fixed at 720, or 4 x the horizon capped at 720."""
    if model == "iTransformer" or (mode == "hist" and model in ("TQNet", "PMDformer")):
        return 720
    return min(max(4 * pred_len, 48), 720)


def build_model(model: str, mode: str, L: int, H: int, n: int, n_fut: int, target_idx: list) -> nn.Module:
    if mode == "hist":
        return {"TimeBase": lambda: bm.TimeBase(L, H, n, seg_len=6, n_basis=8),
                "TQNet": lambda: bm.TQNet(L, H, n),
                "iTransformer": lambda: bm.iTransformer(L, H, n),
                "PMDformer": lambda: bm.PMDformer(L, H, n),
                "LSTM": lambda: bm.LSTMForecaster(n, H, n)}[model]()
    return getattr(bm, f"{model}FutWeather")(L, H, n, n_fut, target_idx)


def load_history(data_dir: Path, times: pd.Series):
    """Measured values on the common time axis: standardised on 2016, forward-filled, plus a 'measured' mask."""
    cache = data_dir / "baseline_history.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    parts = []
    for t in ws.TURBINES:
        g = pd.read_pickle(data_dir / f"{t}.pkl").set_index("Timestamp")[HISTORY]
        parts.append(g.reindex(pd.DatetimeIndex(times)).add_prefix(f"{t}_"))
    raw = pd.concat(parts, axis=1)
    train = raw.index.year == 2016
    mean, std = raw[train].mean(), raw[train].std(ddof=0)
    out = (((raw.ffill().bfill() - mean) / std).astype(np.float32), raw.notna().to_numpy())
    pd.to_pickle(out, cache)
    return out


def run(d: ws.Data, hist: pd.DataFrame, measured: np.ndarray, model_name: str, mode: str, H: int, seed: int, args) -> None:
    name = f"H{H}_{model_name}_{mode}{'3' if mode == 'fw' and args.weather == 'original' else ''}_s{seed}"
    done, resume = args.out_dir / f"metrics_{name}.csv", args.out_dir / f"resume_{name}.pt"
    if done.exists():
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L = look_back(model_name, mode, H)
    win = ws.make_windows(d, L, H)
    fut = d.fut if args.weather == "same" else hist[[f"{t}_{c}" for t in ws.TURBINES for c in ORIGINAL_WEATHER]]
    target_idx = [hist.columns.get_loc(f"{t}_{ws.TARGET}") for t in ws.TURBINES]

    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    X, M, Z = to(hist.to_numpy()), to(measured.astype(np.float32)), to(fut.to_numpy())
    micro = 8 if (model_name, mode) == ("PMDformer", "fw") and H >= 720 else BATCH   # fits a 4 GB GPU
    past, ahead = torch.arange(L, device=device), torch.arange(L, L + H, device=device)
    tr, va, te = (to(win[k]) for k in ("train", "val", "test"))

    ws.set_seed(seed)
    model = build_model(model_name, mode, L, H, hist.shape[1], fut.shape[1], target_idx).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR[model_name], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    def forward(idx: torch.Tensor):
        i, j = idx[:, None] + past, idx[:, None] + ahead
        out = model(X[i], Z[j]) if mode == "fw" else model(X[i])
        pred, orth = out if isinstance(out, tuple) else (out, 0.0)
        return pred, orth, X[j], M[j]

    best, best_epoch, best_state, history, first, spent = np.inf, 0, None, [], 1, 0.0
    if resume.exists():
        s = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        best, best_epoch, best_state, history, spent = s["best"], s["best_epoch"], s["best_state"], s["history"], s["spent"]
        first = len(history) + 1
        print(f"{name}: continuing after epoch {first - 1}", flush=True)

    t0, pace = time.time(), ws.Pace(args.rest)
    for epoch in range(first, args.epochs + 1):
        if epoch - 1 - best_epoch >= PATIENCE:                 # interrupted after the last epoch
            break
        torch.manual_seed(seed * 1000 + epoch)                 # same batches whether resumed or not
        model.train()
        perm, tr_loss, n_batch = tr[torch.randperm(len(tr), device=device)], 0.0, len(tr) // BATCH
        for k in range(n_batch):
            opt.zero_grad()
            idx = perm[k * BATCH:(k + 1) * BATCH]
            total, mse = M[idx[:, None] + ahead].sum(), 0.0
            for part in idx.split(micro):                      # same gradient as one batch of 32
                pred, orth, y, m = forward(part)
                loss = (((pred - y) ** 2) * m).sum() / total
                (loss + LAMBDA_ORTH * orth * len(part) / BATCH).backward()
                mse += loss.detach()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += mse
            pace.step()
        model.eval()
        num = den = 0.0
        with torch.no_grad():
            for idx in va.split(2 * micro):
                pred, _, y, m = forward(idx)
                m = m[..., target_idx]
                num += (((pred - y)[..., target_idx] ** 2) * m).sum().item()
                den += m.sum().item()
                pace.step()
        val = num / den
        sched.step(val)
        history.append(dict(epoch=epoch, train_loss=float(tr_loss) / n_batch, val_loss=val))
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        tmp = resume.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), best=best, history=history,
                        best_epoch=best_epoch, best_state=best_state, spent=spent + time.time() - t0), tmp)
        tmp.replace(resume)
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = torch.cat([forward(i)[0][..., target_idx].cpu() for i in te.split(8)]).numpy()
    pred = (np.clip(pred * d.scale + d.mean, 0, 2000) - d.mean) / d.scale

    rows = win["test"][:, None] + np.arange(L, L + H)
    res = ws.score(pred, d.y[rows], d.ok[rows], d.scale)
    res.insert(0, "horizon", H); res.insert(1, "variant", name.split("_", 1)[1].rsplit("_", 1)[0]); res.insert(2, "seed", seed)
    res["best_epoch"], res["epochs"], res["val_loss"] = best_epoch, len(history), best
    res["params"] = sum(p.numel() for p in model.parameters())
    pd.DataFrame(history).to_csv(args.out_dir / f"history_{name}.csv", index=False)
    np.savez_compressed(args.out_dir / f"pred_{name}.npz", time=d.time.to_numpy()[rows].astype("datetime64[s]"), ok=d.ok[rows],
                        pred_kw=(pred * d.scale + d.mean).astype(np.float32), true_kw=(d.y[rows] * d.scale + d.mean).astype(np.float32))
    res.to_csv(done, index=False)
    resume.unlink()
    print(f"{name}: MAE {res.MAE.mean():.4f} RMSE {res.RMSE.mean():.4f} | best epoch {best_epoch}/{len(history)} | "
          f"windows {len(tr)}/{len(va)}/{len(te)} | {(spent + time.time() - t0) / 60:.0f} min", flush=True)


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=here / "data")
    ap.add_argument("--out-dir", type=Path, default=here / "results")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--modes", nargs="+", default=["hist", "fw"], choices=["hist", "fw"])
    ap.add_argument("--weather", default="same", choices=["same", "original"])
    ap.add_argument("--horizons", type=int, nargs="+", default=ws.PRED_LENS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--rest", type=float, default=0.0, help="idle time as a fraction of working time")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    cache = args.data_dir / "features.pkl"
    d = ws.Data(**pd.read_pickle(cache)) if cache.exists() else ws.build_data(args.data_dir)
    if not cache.exists():
        pd.to_pickle(dict(vars(d)), cache)
    hist, measured = load_history(args.data_dir, d.time)
    for seed in args.seeds:
        for H in args.horizons:
            for model in args.models:
                for mode in args.modes:
                    run(d, hist, measured, model, mode, H, seed, args)


if __name__ == "__main__":
    main()
