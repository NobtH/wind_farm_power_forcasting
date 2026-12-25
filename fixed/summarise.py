"""Mean over turbines, then mean (and standard deviation) over seeds, for every finished run."""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent / "results"
d = pd.concat([pd.read_csv(f) for f in sorted(R.glob("metrics_*.csv"))])
s = d.groupby(["variant", "horizon", "seed"])[["MAE", "RMSE"]].mean().groupby(["variant", "horizon"])
for m in ("MAE", "RMSE"):
    print(f"\n{m} (seeds: mean +- sd [number])")
    a = s[m].agg(["mean", "std", "count"])
    t = a.apply(lambda r: f"{r['mean']:.3f}" + (f" +-{r['std']:.3f}" if r["count"] > 1 else "") + f" [{int(r['count'])}]", axis=1)
    print(t.unstack("horizon").fillna("-").to_string())
