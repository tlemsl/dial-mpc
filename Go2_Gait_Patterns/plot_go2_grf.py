#!/usr/bin/env python3
"""Measure foot ground-reaction forces (GRF) from Go2 ``*_states.npy`` via MuJoCo.

Replays each campaign cell with ``mjx_scene_force.xml``, reads floor–foot
contacts (``mj_contactForce``), and writes per-cell PNGs + summary plots.

Usage (needs ``mujoco``):

  python3 Go2_Gait_Patterns/plot_go2_grf.py
  python3 Go2_Gait_Patterns/plot_go2_grf.py --root Go2_Gait_Patterns --out _analysis/grf
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    import mujoco
except ImportError as e:  # pragma: no cover
    raise SystemExit("mujoco required: pip install mujoco") from e

ROOT_DEFAULT = Path(__file__).resolve().parent
GAITS = ("walk", "trot", "canter", "gallop")
VX_LIST = [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0]
# Match GO2_FOOT_NAMES / rollout foot_contact columns.
FOOT_ORDER = ("FL", "FR", "RL", "RR")
NU, NQ, NV = 12, 19, 18


def _latest(paths: List[Path]) -> Optional[Path]:
    return sorted(paths)[-1] if paths else None


def _ramp_t0(vx: float) -> float:
    if vx <= 0.8:
        return 1.0
    if vx <= 1.4:
        return 2.0
    return 3.0


def _model_path(repo: Path) -> Path:
    return repo / "dial_mpc" / "models" / "unitree_go2" / "mjx_scene_force.xml"


class GrfExtractor:
    def __init__(self, model_xml: Path):
        self.model = mujoco.MjModel.from_xml_path(str(model_xml))
        self.data = mujoco.MjData(self.model)
        self.floor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        self.foot_geom: Dict[str, int] = {}
        for name in FOOT_ORDER:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid < 0:
                raise RuntimeError(f"missing foot geom {name} in {model_xml}")
            self.foot_geom[name] = gid
        self._foot_ids = set(self.foot_geom.values())

    def forces_world(self, row: np.ndarray) -> np.ndarray:
        """Return (4, 3) world-frame force on each foot [N] (FL,FR,RL,RR).

        Positive Fz = upward force on the robot (ground push).
        """
        d = self.data
        m = self.model
        d.qpos[:] = row[1 : 1 + NQ]
        d.qvel[:] = row[1 + NQ : 1 + NQ + NV]
        d.ctrl[:] = row[1 + NQ + NV : 1 + NQ + NV + NU]
        mujoco.mj_forward(m, d)

        out = {k: np.zeros(3, dtype=np.float64) for k in FOOT_ORDER}
        f6 = np.zeros(6, dtype=np.float64)
        geom_to_foot = {v: k for k, v in self.foot_geom.items()}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == self.floor_id and g2 in self._foot_ids:
                foot = geom_to_foot[g2]
                sign = -1.0  # force on foot = -force on floor
            elif g2 == self.floor_id and g1 in self._foot_ids:
                foot = geom_to_foot[g1]
                sign = 1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            # Contact frame columns: normal, tangent1, tangent2.
            R = np.column_stack((c.frame[0:3], c.frame[3:6], c.frame[6:9]))
            # mj_contactForce is on geom1; flip so Fz>0 is upward on the robot.
            out[foot] -= sign * (R @ f6[:3])
        return np.stack([out[k] for k in FOOT_ORDER], axis=0)


def extract_cell(
    extractor: GrfExtractor, states_path: Path, dt: float, vx_cmd: float
) -> Dict[str, np.ndarray]:
    states = np.load(states_path)
    expect = 1 + NQ + NV + NU
    if states.ndim != 2 or states.shape[1] < expect:
        raise ValueError(f"{states_path}: bad shape {states.shape}")
    t = np.arange(states.shape[0], dtype=np.float64) * float(dt)
    F = np.zeros((states.shape[0], 4, 3), dtype=np.float64)
    for i in range(states.shape[0]):
        F[i] = extractor.forces_world(states[i])
    Fz = F[:, :, 2]
    t0 = _ramp_t0(vx_cmd)
    steady = t >= t0
    if not np.any(steady):
        steady = np.ones_like(t, dtype=bool)
    peak = np.max(Fz[steady], axis=0)
    mean_stance = np.array(
        [
            float(np.mean(Fz[steady, j][Fz[steady, j] > 1.0]))
            if np.any(Fz[steady, j] > 1.0)
            else 0.0
            for j in range(4)
        ]
    )
    sum_fz = np.sum(Fz, axis=1)
    return {
        "time": t,
        "F": F,
        "Fz": Fz,
        "sum_Fz": sum_fz,
        "steady_mask": steady,
        "peak_Fz": peak,
        "mean_stance_Fz": mean_stance,
        "mean_sum_Fz_steady": np.asarray(np.mean(sum_fz[steady]), dtype=np.float64),
        "p95_sum_Fz_steady": np.asarray(np.percentile(sum_fz[steady], 95), dtype=np.float64),
        "steady_t0": np.asarray(t0, dtype=np.float64),
        "dt": np.asarray(dt, dtype=np.float64),
    }


def plot_cell(
    out_png: Path,
    gait: str,
    vx: float,
    time: np.ndarray,
    Fz: np.ndarray,
    steady_t0: float,
) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(9, 7), sharex=True)
    colors = ("#4c78a8", "#f58518", "#54a24b", "#e45756")
    for j, (ax, foot, c) in enumerate(zip(axes, FOOT_ORDER, colors)):
        ax.plot(time, Fz[:, j], color=c, lw=1.0)
        ax.axvline(steady_t0, color="gray", ls="--", lw=0.8, alpha=0.7)
        ax.set_ylabel(f"{foot} Fz [N]")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=min(0.0, float(np.min(Fz[:, j])) * 1.05))
    axes[-1].set_xlabel("time [s]")
    axes[0].set_title(
        f"{gait} @ vx*={vx:.1f} m/s — foot GRF Fz (up +) · dashed=ramp end"
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_summaries(rows: List[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Peak Fz (max over feet, steady) vs vx
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for gait in GAITS:
        xs, ys = [], []
        for r in rows:
            if r["gait"] != gait:
                continue
            xs.append(r["vx_cmd"])
            ys.append(float(np.max(r["peak_Fz"])))
        if xs:
            ax.plot(xs, ys, "o-", label=gait)
    ax.set_xlabel("commanded vx [m/s]")
    ax.set_ylabel("peak foot Fz [N] (steady)")
    ax.set_title("Peak vertical GRF vs speed")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "grf_peak_Fz_vs_vx.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for gait in GAITS:
        xs, ys = [], []
        for r in rows:
            if r["gait"] != gait:
                continue
            xs.append(r["vx_cmd"])
            ys.append(r["mean_sum_Fz_steady"])
        if xs:
            ax.plot(xs, ys, "o-", label=gait)
    ax.axhline(15.0 * 9.81, color="k", ls=":", lw=1, label="mg (15 kg)")
    ax.set_xlabel("commanded vx [m/s]")
    ax.set_ylabel("mean Σ Fz [N] (steady)")
    ax.set_title("Mean total vertical GRF vs speed")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "grf_mean_sum_Fz_vs_vx.png", dpi=140)
    plt.close(fig)

    # One panel per gait: Fz traces at mid speed (0.8) already saved per cell;
    # overview grid of peak Fz per foot.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, gait in zip(axes.ravel(), GAITS):
        for j, foot in enumerate(FOOT_ORDER):
            xs, ys = [], []
            for r in rows:
                if r["gait"] != gait:
                    continue
                xs.append(r["vx_cmd"])
                ys.append(float(r["peak_Fz"][j]))
            ax.plot(xs, ys, "o-", label=foot, ms=4)
        ax.set_title(gait)
        ax.grid(True, alpha=0.3)
        ax.set_ylabel("peak Fz [N]")
    axes[1, 0].set_xlabel("vx* [m/s]")
    axes[1, 1].set_xlabel("vx* [m/s]")
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("Per-foot peak vertical GRF vs speed", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "grf_peak_Fz_per_foot_vs_vx.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=ROOT_DEFAULT,
        help="Go2_Gait_Patterns directory",
    )
    p.add_argument(
        "--repo",
        type=Path,
        default=ROOT_DEFAULT.parent,
        help="dial-mpc repo root (for MJCF)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output dir (default: <root>/_analysis/grf)",
    )
    p.add_argument("--dt", type=float, default=0.02)
    args = p.parse_args()
    root: Path = args.root.resolve()
    out_dir = (args.out or (root / "_analysis" / "grf")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_xml = _model_path(args.repo.resolve())
    if not model_xml.is_file():
        raise SystemExit(f"MJCF not found: {model_xml}")
    extractor = GrfExtractor(model_xml)

    rows: List[dict] = []
    for gait in GAITS:
        for vx in VX_LIST:
            run = root / gait / f"run_vx{vx:.1f}"
            states = _latest(list(run.glob("*_states.npy"))) if run.is_dir() else None
            if states is None:
                print(f"[MISS] {gait} vx={vx:.1f}")
                continue
            print(f"[GRF] {gait} vx={vx:.1f} <- {states.name}")
            met = extract_cell(extractor, states, dt=args.dt, vx_cmd=vx)
            stem = f"{gait}_vx{vx:.1f}"
            np.savez_compressed(
                out_dir / f"{stem}_grf.npz",
                time=met["time"],
                F=met["F"],
                Fz=met["Fz"],
                sum_Fz=met["sum_Fz"],
                steady_mask=met["steady_mask"],
                peak_Fz=met["peak_Fz"],
                mean_stance_Fz=met["mean_stance_Fz"],
                mean_sum_Fz_steady=met["mean_sum_Fz_steady"],
                p95_sum_Fz_steady=met["p95_sum_Fz_steady"],
                steady_t0=met["steady_t0"],
                dt=met["dt"],
                foot_names=np.asarray(FOOT_ORDER),
                gait=np.asarray(gait),
                vx_cmd=np.asarray(vx, dtype=np.float64),
                states_path=np.asarray(str(states)),
            )
            plot_cell(
                out_dir / f"{stem}_grf.png",
                gait,
                vx,
                met["time"],
                met["Fz"],
                float(met["steady_t0"]),
            )
            rows.append(
                dict(
                    gait=gait,
                    vx_cmd=vx,
                    peak_Fz=met["peak_Fz"],
                    mean_stance_Fz=met["mean_stance_Fz"],
                    mean_sum_Fz_steady=float(met["mean_sum_Fz_steady"]),
                    p95_sum_Fz_steady=float(met["p95_sum_Fz_steady"]),
                    states=str(states),
                )
            )

    plot_summaries(rows, out_dir)

    csv_path = out_dir / "grf_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "gait",
                "vx_cmd",
                "mean_sum_Fz_steady",
                "p95_sum_Fz_steady",
                "peak_Fz_FL",
                "peak_Fz_FR",
                "peak_Fz_RL",
                "peak_Fz_RR",
                "states",
            ]
        )
        for r in rows:
            pk = r["peak_Fz"]
            w.writerow(
                [
                    r["gait"],
                    r["vx_cmd"],
                    f"{r['mean_sum_Fz_steady']:.3f}",
                    f"{r['p95_sum_Fz_steady']:.3f}",
                    f"{pk[0]:.3f}",
                    f"{pk[1]:.3f}",
                    f"{pk[2]:.3f}",
                    f"{pk[3]:.3f}",
                    r["states"],
                ]
            )

    summary = [
        {
            "gait": r["gait"],
            "vx_cmd": r["vx_cmd"],
            "mean_sum_Fz_steady": r["mean_sum_Fz_steady"],
            "p95_sum_Fz_steady": r["p95_sum_Fz_steady"],
            "peak_Fz": [float(x) for x in r["peak_Fz"]],
        }
        for r in rows
    ]
    (out_dir / "grf_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {len(rows)} cells → {out_dir}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
