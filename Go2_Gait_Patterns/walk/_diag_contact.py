#!/usr/bin/env python3
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent
print(
    f"{'vx':>4} {'mvx':>6} {'err%':>5} {'dFL':>5} {'dFR':>5} {'dRL':>5} {'dRR':>5} "
    f"{'F-R':>6} {'onlyF':>5} {'onlyR':>5} {'n>=3':>5} {'flight':>6}"
)
for vx in [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0]:
    d = root / f"run_vx{vx:.1f}"
    rolls = sorted(d.glob("*_rollout.npz")) if d.is_dir() else []
    mets = sorted(d.glob("*_metrics.npz")) if d.is_dir() else []
    if not rolls:
        print(f"{vx:4.1f} missing")
        continue
    r = np.load(rolls[-1])
    m = np.load(mets[-1]) if mets else None
    fc = r["foot_contact"]
    t = r["time"]
    fc = fc[t >= 1.0]
    duty = fc.mean(0)
    front = fc[:, 0] | fc[:, 1]
    rear = fc[:, 2] | fc[:, 3]
    only_f = (front & ~rear).mean()
    only_r = (rear & ~front).mean()
    flight = (~front & ~rear).mean()
    nd = (fc.sum(1) >= 3).mean()
    mvx = float(m["mean_vx_steady"]) if m is not None else float("nan")
    err = abs(mvx - vx) / vx * 100
    print(
        f"{vx:4.1f} {mvx:6.3f} {err:5.1f} {duty[0]:5.2f} {duty[1]:5.2f} "
        f"{duty[2]:5.2f} {duty[3]:5.2f} {duty[:2].mean()-duty[2:].mean():+6.2f} "
        f"{only_f:5.2f} {only_r:5.2f} {nd:5.2f} {flight:6.2f}"
    )
