#!/usr/bin/env python3
"""
Work through every experiment on the corrected data, one run at a time and at low priority.

    python fixed/run_all.py            # rests half as long as it works
    python fixed/run_all.py --rest 1   # gentler
    python fixed/run_all.py --rest 0   # full speed

Safe to stop (Ctrl+C) or to lose power: start it again and it carries on. Finished runs are
skipped; an interrupted baseline continues from its last epoch, the proposed model restarts
only the run it was in. Results: fixed/results/metrics_*.csv; summarise.py makes the tables.
"""
import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIGHT = ["TimeBase", "TQNet", "iTransformer", "LSTM"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rest", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    args = ap.parse_args()

    lock = socket.socket()                                     # refuse to start a second copy
    try:
        lock.bind(("127.0.0.1", 48613))
    except OSError:
        sys.exit("run_all.py is already running")

    jobs = []
    for seed in args.seeds:
        jobs += [["run_baselines.py", "--models", *LIGHT, "--seeds", seed],
                 ["weather_soh_power_fixed.py", "--seeds", seed],
                 ["run_baselines.py", "--models", "PMDformer", "--seeds", seed]]   # by far the slowest
    flags = subprocess.IDLE_PRIORITY_CLASS if os.name == "nt" else 0
    failed = 0
    for job in jobs:
        cmd = [sys.executable, "-W", "ignore", str(HERE / job[0]), *map(str, job[1:]), "--rest", str(args.rest)]
        print(">", *cmd[3:], flush=True)
        failed += subprocess.run(cmd, creationflags=flags).returncode != 0
    sys.exit(f"{failed} job(s) failed" if failed else 0)


if __name__ == "__main__":
    main()
