#!/usr/bin/env python3
"""Compare canter high-speed tune @ 1.4 vs baseline (does not touch baseline)."""

from __future__ import annotations

import sys
from pathlib import Path

# import sibling diag
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _diag_track import analyze_one  # noqa: E402

TUNE = Path(__file__).resolve().parent
CANTER = TUNE.parent
MPC = CANTER.parents[1]
MODEL = MPC / "dial_mpc/models/unitree_go2/mjx_go2_force.xml"
VX = 1.4

# (label, run_dir, duty, cadence, amp)
ROWS = [
    ("baseline", CANTER / "run_vx1.4", 0.40, 4.0, 0.06),
    ("default_rg0.3", TUNE / "run_vx1.4_default_rg0.3", 0.40, 4.0, 0.06),
    ("d055_c3.5_a08", TUNE / "run_vx1.4_d055_c3.5_a08_rg0.3", 0.55, 3.5, 0.08),
    ("d065_c3.5_a08", TUNE / "run_vx1.4_d065_c3.5_a08_rg0.3", 0.65, 3.5, 0.08),
    ("d055_c3.0_a08", TUNE / "run_vx1.4_d055_c3.0_a08_rg0.3", 0.55, 3.0, 0.08),
    ("d055_c4.0_a08", TUNE / "run_vx1.4_d055_c4.0_a08_rg0.3", 0.55, 4.0, 0.08),
    ("d055_c3.5_a10", TUNE / "run_vx1.4_d055_c3.5_a10_rg0.3", 0.55, 3.5, 0.10),
]


def main():
    print(
        f"{'cfg':14s} {'mvx':>6} {'err%':>5} {'rmse':>6} "
        f"{'gaitR':>7} {'cMatch':>6} {'duty':>5} {'fly':>5} {'FRsync':>6}"
    )
    for name, d, duty, cad, amp in ROWS:
        if not d.is_dir():
            print(f"{name:14s} MISSING")
            continue
        row = analyze_one(d, MODEL, VX, duty=duty, cadence=cad, amp=amp)
        if row is None:
            print(f"{name:14s} MISSING")
            continue
        print(
            f"{name:14s} {row['mean_vx']:6.3f} {100 * row['rel_err']:5.1f} "
            f"{row['rmse_vx']:6.3f} {row['mean_gait_rew']:7.2f} "
            f"{row['contact_match']:6.2f} {row['duty_mean']:5.2f} "
            f"{row['flight']:5.2f} {row['diag_sync']:6.2f}"
        )


if __name__ == "__main__":
    main()
