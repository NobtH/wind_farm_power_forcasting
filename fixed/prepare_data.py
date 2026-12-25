"""Rebuild the per-turbine files from the raw EDP exports.

Difference from notebooks/merge_data.ipynb + split_data.ipynb: the met-mast table is
LEFT-joined, so SCADA rows are kept when the mast has no record (it is silent for
about four months in early 2017). Duplicate timestamps are reported and collapsed.

    python fixed/prepare_data.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "turbine_data"
OUT = Path(__file__).resolve().parent / "data"
SIGNALS = ["wind-farm-1-signals-2016.xlsx", "data_wind_prod Signal 2017.xlsx"]
MAST = ["wind-farm-1-metmast-2016.xlsx", "wind-farm-1-metmast 2017.xlsx"]


def read(name: str) -> pd.DataFrame:
    df = pd.read_excel(RAW / name)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_localize(None)
    return df


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        s16, s17, m16, m17 = ex.map(read, SIGNALS + MAST)

    mast = pd.concat([m16, m17]).sort_values("Timestamp", kind="stable")
    mast = mast.drop_duplicates("Timestamp", keep="first")
    signals = pd.concat([s16, s17]).sort_values("Timestamp", kind="stable")

    for turbine, g in signals.groupby("Turbine_ID"):
        dup = int(g["Timestamp"].duplicated().sum())
        g = g.drop_duplicates("Timestamp", keep="first")
        inner = int(g["Timestamp"].isin(mast["Timestamp"]).sum())
        g = g.merge(mast, on="Timestamp", how="left", suffixes=("", "_mast"), validate="one_to_one")
        g.reset_index(drop=True).to_pickle(OUT / f"{turbine}.pkl")
        print(f"{turbine}: {len(g)} rows kept ({inner} with an inner join), "
              f"{dup} duplicate timestamps dropped, {g['Timestamp'].min()} to {g['Timestamp'].max()}")


if __name__ == "__main__":
    main()
