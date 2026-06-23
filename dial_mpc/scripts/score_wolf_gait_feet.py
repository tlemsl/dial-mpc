#!/usr/bin/env python3
"""Score front vs back foot gait tracking from a dial-mpc rollout HTML or live replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from dial_mpc.envs.wolf_env import WolfEnv, WolfEnvConfig, _wolf_trot_v20_params, _wolf_trot_v20_amps
from dial_mpc.utils.function_utils import get_foot_step
from dial_mpc.utils.io_utils import get_example_path, load_dataclass_from_dict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True, help="Npy with shape (T,4) foot z")
    parser.add_argument("--dt", type=float, default=0.02)
    args = parser.parse_args()

    z_feet = np.load(args.states)
    t = jnp.arange(z_feet.shape[0]) * args.dt
    duty, cadence, _ = _wolf_trot_v20_params()
    amps = _wolf_trot_v20_amps()
    phases = jnp.array([0.0, 0.5, 0.5, 0.0])
    z_tar = np.asarray(
        jax.vmap(lambda ti: get_foot_step(duty, cadence, amps, phases, ti))(t)
    )
    err = ((z_tar - z_feet) / 0.05) ** 2
    names = ["FL", "FR", "BL", "BR"]
    for i, n in enumerate(names):
        print(f"{n}: mean err {err[:, i].mean():.3f}")
    print(f"front mean {err[:, :2].mean():.3f}  back mean {err[:, 2:].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
