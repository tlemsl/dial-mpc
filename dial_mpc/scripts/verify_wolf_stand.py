#!/usr/bin/env python3
"""Quick gate for Wolf standing rollout outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def latest_states(output_dir: Path) -> Path:
    candidates = sorted(output_dir.glob("*_states.npy"))
    if not candidates:
        raise FileNotFoundError(
            f"No *_states.npy found in {output_dir}. Run `dial-mpc --example wolf_stand` first."
        )
    return candidates[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("wolf_stand"))
    parser.add_argument("--min-base-z", type=float, default=0.45)
    parser.add_argument("--max-roll-pitch", type=float, default=0.6)
    args = parser.parse_args()

    states_path = latest_states(args.output_dir)
    data = np.load(states_path)
    # Saved layout: [step, qpos..., qvel..., ctrl...]
    # qpos indices: [x,y,z,qw,qx,qy,qz,joints...]
    base_z = data[:, 3]
    quat = data[:, 4:8]

    # Roll/pitch from quaternion, conservative gate.
    qw, qx, qy, qz = quat.T
    roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    max_tilt = np.max(np.abs(np.stack([roll, pitch], axis=1)))
    min_z = float(np.min(base_z))

    print(f"states: {states_path}")
    print(f"min base_z = {min_z:.4f}")
    print(f"max |roll/pitch| = {max_tilt:.4f} rad")

    ok = True
    if min_z < args.min_base_z:
        print(f"FAIL: min base_z < {args.min_base_z:.3f}")
        ok = False
    if max_tilt > args.max_roll_pitch:
        print(f"FAIL: max tilt > {args.max_roll_pitch:.3f} rad")
        ok = False

    if ok:
        print("PASS: wolf standing gate")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
