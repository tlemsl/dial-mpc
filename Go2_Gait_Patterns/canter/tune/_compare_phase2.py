#!/usr/bin/env python3
"""Compare baseline vs winner (d055_c3.5_a10_rg0.3) on high-speed canter grid."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _diag_track import analyze_one  # noqa: E402

TUNE = Path(__file__).resolve().parent
CANTER = TUNE.parent
MPC = CANTER.parents[1]
MODEL = MPC / "dial_mpc/models/unitree_go2/mjx_go2_force.xml"

WIN = dict(duty=0.55, cadence=3.5, amp=0.10)
BASE = dict(duty=0.40, cadence=4.0, amp=0.06)


def main():
    print(
        f"{'vx':>4} {'cfg':10s} {'mvx':>6} {'err%':>5} {'rmse':>6} "
        f"{'gaitR':>7} {'cMatch':>6} {'duty':>5} {'fly':>5} {'FRsync':>6}"
    )
    for vx in (1.1, 1.4, 1.7, 2.0):
        rows = [
            ("baseline", CANTER / f"run_vx{vx:.1f}", BASE),
            ("winner", TUNE / f"run_vx{vx:.1f}_d055_c3.5_a10_rg0.3", WIN),
        ]
        for name, d, sched in rows:
            if not d.is_dir():
                print(f"{vx:4.1f} {name:10s} MISSING")
                continue
            row = analyze_one(d, MODEL, vx, **sched)
            if row is None:
                print(f"{vx:4.1f} {name:10s} MISSING")
                continue
            print(
                f"{vx:4.1f} {name:10s} {row['mean_vx']:6.3f} {100 * row['rel_err']:5.1f} "
                f"{row['rmse_vx']:6.3f} {row['mean_gait_rew']:7.2f} "
                f"{row['contact_match']:6.2f} {row['duty_mean']:5.2f} "
                f"{row['flight']:5.2f} {row['diag_sync']:6.2f}"
            )


if __name__ == "__main__":
    main()
