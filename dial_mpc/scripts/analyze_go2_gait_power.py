#!/usr/bin/env python3
"""Enrich Go2 ``*_rollout.npz`` with battery-proxy metrics (5 analysis groups).

Usage (from gait folder or with paths):

  python3 dial_mpc/scripts/analyze_go2_gait_power.py \\
      Go2_Gait_Patterns/trot/unitree_go2_trot/20260731-145812_rollout.npz

Writes ``*_metrics.npz`` next to the rollout (or ``--in-place`` updates rollout).
If ``vel_body`` is NaN, rebuilds it from sibling ``*_states.npy`` when present.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Optional

import numpy as np

# Allow running as a script without install.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dial_mpc.utils.go2_joints import (  # noqa: E402
    GO2_ETA,
    GO2_GEAR_RATIO_N,
    GO2_KNEE_EXTRA_GEAR,
    GO2_MASS_KG,
    GO2_MOTOR_KM,
    GO2_MOTOR_KT,
    GO2_MOTOR_R,
)
from dial_mpc.utils.rollout_export import (  # noqa: E402
    default_ramp_up_time,
    enrich_rollout_npz_file,
)


def _quat_to_mat_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def vel_body_from_states_npy(states_path: str, nu: int = 12) -> np.ndarray:
    """Rebuild body-frame base linear velocity from dial-mpc ``*_states.npy``.

    Row layout: [step, qpos(7+nu), qvel(6+nu), ctrl(nu)].
    """
    data = np.load(states_path)
    nq = 7 + nu
    nv = 6 + nu
    expect = 1 + nq + nv + nu
    if data.shape[1] < expect:
        raise ValueError(f"{states_path}: expected >= {expect} cols, got {data.shape[1]}")
    qpos = data[:, 1 : 1 + nq]
    qvel = data[:, 1 + nq : 1 + nq + nv]
    v_w = qvel[:, 0:3]
    quat = qpos[:, 3:7]
    out = np.zeros((data.shape[0], 3), dtype=np.float64)
    for i in range(data.shape[0]):
        R = _quat_to_mat_wxyz(quat[i])
        out[i] = R.T @ v_w[i]
    return out


def _sibling_states(npz_path: str) -> Optional[str]:
    stem = npz_path.replace("_rollout.npz", "")
    cand = stem + "_states.npy"
    if os.path.isfile(cand):
        return cand
    # timestamp_states.npy without .npy double
    matches = sorted(glob.glob(stem + "_states*.npy"))
    return matches[-1] if matches else None


def _print_summary(path: str) -> None:
    d = np.load(path, allow_pickle=True)
    keys = set(d.files)
    print(f"\n=== {path} ===")
    for k in (
        "gait",
        "default_vx",
        "mean_vx_steady",
        "mean_P_mech_pos",
        "mean_P_mech_abs",
        "mean_P_elec",
        "CoT_pos",
        "CoT_abs",
        "CoT_elec",
        "motor_km",
        "gear_ratio_n",
        "knee_extra_gear",
        "duty_ratio",
        "frac_drive",
        "frac_brake",
    ):
        if k in keys:
            print(f"  {k}: {d[k]}")
    print(
        "  fields: P_joint, P_mech_*, I_est, P_elec=Σ(τ/(KM N_j))² "
        "(calf N_j=N·N_extra), CoT_*, tau_abs_*, quad_*, duty_ratio, ..."
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rollout_npz", type=str, help="Path to *_rollout.npz")
    p.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the rollout NPZ instead of writing *_metrics.npz",
    )
    p.add_argument("--output", type=str, default=None, help="Explicit output NPZ path")
    p.add_argument("--mass-kg", type=float, default=GO2_MASS_KG)
    p.add_argument(
        "--motor-km",
        type=float,
        default=GO2_MOTOR_KM,
        help="Motor-side torque constant K_M [Nm/A] (GO-M8010-6 default)",
    )
    p.add_argument(
        "--gear-ratio-n",
        type=float,
        default=GO2_GEAR_RATIO_N,
        help="Actuator planetary gear ratio N (GO-M8010-6 default 6.33)",
    )
    p.add_argument(
        "--knee-extra-gear",
        type=float,
        default=GO2_KNEE_EXTRA_GEAR,
        help="Extra calf gear after actuator (default 45.43/23.7≈1.916)",
    )
    p.add_argument(
        "--motor-kt",
        type=float,
        default=GO2_MOTOR_KT,
        help="Legacy hip/thigh joint-side Kt; ignored when --motor-km and --gear-ratio-n set",
    )
    p.add_argument(
        "--motor-r",
        type=float,
        default=GO2_MOTOR_R,
        help="Unused under P_elec=(τ/(KM N_j))²; kept for NPZ compat",
    )
    p.add_argument("--eta", type=float, default=GO2_ETA)
    p.add_argument(
        "--steady-t0",
        type=float,
        default=None,
        help="Steady window start [s]. Default: ramp_up_time from --default-vx "
        "(1.0 / 2.0 / 3.0 for vx≤0.8 / ≤1.4 / else).",
    )
    p.add_argument("--gait", type=str, default="")
    p.add_argument("--default-vx", type=float, default=float("nan"))
    p.add_argument(
        "--states",
        type=str,
        default=None,
        help="Optional *_states.npy to rebuild vel_body",
    )
    args = p.parse_args()

    npz_path = os.path.abspath(args.rollout_npz)
    raw = np.load(npz_path, allow_pickle=True)
    vb = np.asarray(raw["vel_body"], dtype=np.float64)
    nu = int(np.asarray(raw["tau"]).shape[1])

    if not np.isfinite(vb).any():
        states = args.states or _sibling_states(npz_path)
        if states is None:
            print(
                "WARNING: vel_body is NaN and no *_states.npy found; "
                "CoT/mean_vx will be NaN until you re-run dial-mpc.",
                file=sys.stderr,
            )
            vb_use = vb
        else:
            print(f"Rebuilding vel_body from {states}")
            vb_use = vel_body_from_states_npy(states, nu=nu)
    else:
        vb_use = vb

    if args.in_place:
        out = npz_path
    else:
        out = args.output or npz_path.replace("_rollout.npz", "_metrics.npz")

    steady_t0 = args.steady_t0
    if steady_t0 is None:
        steady_t0 = default_ramp_up_time(float(args.default_vx))

    dest = enrich_rollout_npz_file(
        npz_path,
        output_path=out,
        vel_body=vb_use,
        gait=args.gait,
        default_vx=args.default_vx,
        mass_kg=args.mass_kg,
        motor_kt=args.motor_kt,
        motor_r=args.motor_r,
        motor_km=args.motor_km,
        gear_ratio_n=args.gear_ratio_n,
        knee_extra_gear=args.knee_extra_gear,
        eta=args.eta,
        steady_t0=steady_t0,
    )
    _print_summary(dest)
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
