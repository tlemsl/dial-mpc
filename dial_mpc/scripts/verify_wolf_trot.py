#!/usr/bin/env python3
"""Quick gate for Wolf trot rollout outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def latest_states(output_dir: Path) -> Path:
    candidates = sorted(output_dir.glob("*_states.npy"))
    if not candidates:
        raise FileNotFoundError(
            f"No *_states.npy found in {output_dir}. Run `dial-mpc --example wolf_trot` first."
        )
    return candidates[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("wolf_trot"))
    parser.add_argument("--min-dx", type=float, default=0.5)
    parser.add_argument("--min-base-z", type=float, default=0.35)
    args = parser.parse_args()

    states_path = latest_states(args.output_dir)
    data = np.load(states_path)
    base_x = data[:, 1]
    base_z = data[:, 3]

    dx = float(base_x[-1] - base_x[0])
    min_z = float(np.min(base_z))
    print(f"states: {states_path}")
    print(f"base_x delta = {dx:.4f}")
    print(f"min base_z = {min_z:.4f}")

    ok = True
    if dx < args.min_dx:
        print(f"FAIL: base_x delta < {args.min_dx:.3f}")
        ok = False
    if min_z < args.min_base_z:
        print(f"FAIL: min base_z < {args.min_base_z:.3f}")
        ok = False

    if ok:
        print("PASS: wolf trot gate")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
