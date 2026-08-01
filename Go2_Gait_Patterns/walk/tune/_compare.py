#!/usr/bin/env python3
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent.parent
print(
    f"{'cfg':12s} {'mvx':>6} {'err%':>5} {'Ppos':>7} {'CoT':>6} "
    f"{'duty':>5} {'n>=3':>5} {'onlyF':>5} {'flight':>6}"
)
rows = [("baseline", root / "run_vx0.8")]
for c in ["cad1.6", "cad1.8", "cad2.0"]:
    rows.append((c, root / "tune" / f"run_vx0.8_{c}"))
for name, d in rows:
    rolls = sorted(d.glob("*_rollout.npz")) if d.is_dir() else []
    mets = sorted(d.glob("*_metrics.npz")) if d.is_dir() else []
    if not rolls:
        print(f"{name:12s} MISSING")
        continue
    r = np.load(rolls[-1])
    m = np.load(mets[-1]) if mets else None
    fc = r["foot_contact"]
    t = r["time"]
    fc = fc[t >= 1.0]
    duty = float(fc.mean())
    front = fc[:, 0] | fc[:, 1]
    rear = fc[:, 2] | fc[:, 3]
    onlyF = float((front & ~rear).mean())
    flight = float((~front & ~rear).mean())
    n3 = float((fc.sum(1) >= 3).mean())
    mvx = float(m["mean_vx_steady"]) if m is not None else float("nan")
    err = abs(mvx - 0.8) / 0.8 * 100
    P = float(m["mean_P_mech_pos"]) if m is not None else float("nan")
    cot = float(m["CoT_pos"]) if m is not None else float("nan")
    print(
        f"{name:12s} {mvx:6.3f} {err:5.1f} {P:7.1f} {cot:6.3f} "
        f"{duty:5.2f} {n3:5.2f} {onlyF:5.2f} {flight:6.2f}"
    )
