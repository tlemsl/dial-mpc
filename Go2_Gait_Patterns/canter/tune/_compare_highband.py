#!/usr/bin/env python3
"""Compare canter high-band gait-param sweep @ 1.7 (reward_gaits fixed 0.3)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _diag_track import analyze_one  # noqa: E402

TUNE = Path(__file__).resolve().parent
CANTER = TUNE.parent
MPC = CANTER.parents[1]
MODEL = MPC / "dial_mpc/models/unitree_go2/mjx_go2_force.xml"
VX = 1.7

# (label, run_dir, duty, cadence, amp)
ROWS = [
    ("baseline", CANTER / "run_vx1.7", 0.40, 4.0, 0.06),
    ("d055_c3.5_a10", TUNE / "run_vx1.7_d055_c3.5_a10_rg0.3", 0.55, 3.5, 0.10),
    ("d055_c4.0_a10", TUNE / "run_vx1.7_d055_c4.0_a10_rg0.3", 0.55, 4.0, 0.10),
    ("d055_c4.5_a10", TUNE / "run_vx1.7_d055_c4.5_a10_rg0.3", 0.55, 4.5, 0.10),
    ("d055_c5.0_a10", TUNE / "run_vx1.7_d055_c5.0_a10_rg0.3", 0.55, 5.0, 0.10),
    ("d050_c4.0_a10", TUNE / "run_vx1.7_d050_c4.0_a10_rg0.3", 0.50, 4.0, 0.10),
    ("d045_c4.0_a10", TUNE / "run_vx1.7_d045_c4.0_a10_rg0.3", 0.45, 4.0, 0.10),
    ("d060_c4.0_a10", TUNE / "run_vx1.7_d060_c4.0_a10_rg0.3", 0.60, 4.0, 0.10),
    ("d055_c4.0_a12", TUNE / "run_vx1.7_d055_c4.0_a12_rg0.3", 0.55, 4.0, 0.12),
    ("d050_c4.5_a12", TUNE / "run_vx1.7_d050_c4.5_a12_rg0.3", 0.50, 4.5, 0.12),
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
