#!/usr/bin/env python3
"""Aggregate Go2 gait × vx *_metrics.npz into CSV + summary plots."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
GAITS = ("walk", "trot", "canter", "gallop")
VX_LIST = [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0]


def _latest(paths):
    return sorted(paths)[-1] if paths else None


def _run_dir(gait: str, vx: float) -> Path | None:
    tag = f"{vx:.1f}"
    for name in (f"run_vx{tag}", f"run_vx{vx:g}"):
        d = ROOT / gait / name
        if d.is_dir():
            return d
    return None


def load_rows():
    rows = []
    for gait in GAITS:
        for vx in VX_LIST:
            d = _run_dir(gait, vx)
            if d is None:
                rows.append(
                    dict(
                        gait=gait,
                        vx_cmd=vx,
                        status="missing",
                    )
                )
                continue
            met = _latest(list(d.glob("*_metrics.npz")))
            roll = _latest(list(d.glob("*_rollout.npz")))
            src = met or roll
            if src is None:
                rows.append(dict(gait=gait, vx_cmd=vx, status="missing"))
                continue
            # enrich on the fly if only rollout
            if met is None:
                import subprocess, sys

                subprocess.check_call(
                    [
                        sys.executable,
                        str(ROOT.parent / "dial_mpc/scripts/analyze_go2_gait_power.py"),
                        str(roll),
                        "--gait",
                        gait,
                        "--default-vx",
                        str(vx),
                    ]
                )
                met = _latest(list(d.glob("*_metrics.npz")))
            data = np.load(met, allow_pickle=True)
            mean_vx = float(np.asarray(data["mean_vx_steady"]))
            err = abs(mean_vx - vx) / max(vx, 1e-6) if np.isfinite(mean_vx) else float("nan")
            duty = np.asarray(data["duty_ratio"], dtype=float)
            rows.append(
                dict(
                    gait=gait,
                    vx_cmd=vx,
                    status="ok",
                    mean_vx=mean_vx,
                    vx_err_rel=err,
                    mean_P_mech_pos=float(data["mean_P_mech_pos"]),
                    mean_P_mech_abs=float(data["mean_P_mech_abs"]),
                    mean_P_elec=float(data["mean_P_elec"]),
                    CoT_pos=float(data["CoT_pos"]),
                    CoT_abs=float(data["CoT_abs"]),
                    CoT_elec=float(data["CoT_elec"]),
                    duty_mean=float(np.mean(duty)),
                    frac_drive=float(data["frac_drive"]),
                    frac_brake=float(data["frac_brake"]),
                    path=str(met),
                )
            )
    return rows


def write_csv(rows, path: Path):
    keys = [
        "gait",
        "vx_cmd",
        "status",
        "mean_vx",
        "vx_err_rel",
        "mean_P_mech_pos",
        "mean_P_mech_abs",
        "mean_P_elec",
        "CoT_pos",
        "CoT_abs",
        "CoT_elec",
        "duty_mean",
        "frac_drive",
        "frac_brake",
        "path",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot_curves(rows, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if r.get("status") == "ok"]
    metrics = [
        ("CoT_pos", "Cost of Transport (P_mech_pos)"),
        ("mean_P_mech_pos", "Mean mechanical power [W] (positive)"),
        ("duty_mean", "Mean foot duty ratio"),
        ("vx_err_rel", "Relative speed error |v-v*| / v*"),
    ]
    for key, title in metrics:
        fig, ax = plt.subplots(figsize=(7, 4))
        for gait in GAITS:
            xs, ys = [], []
            for r in ok:
                if r["gait"] != gait:
                    continue
                xs.append(r["vx_cmd"])
                ys.append(r[key])
            if xs:
                ax.plot(xs, ys, "o-", label=gait)
        ax.set_xlabel("commanded vx [m/s]")
        ax.set_ylabel(key)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{key}_vs_vx.png", dpi=140)
        plt.close(fig)


def main():
    rows = load_rows()
    out = ROOT / "_analysis"
    out.mkdir(exist_ok=True)
    csv_path = out / "gait_vx_summary.csv"
    write_csv(rows, csv_path)
    plot_curves(rows, out)

    print(f"{'gait':6s} {'vx':>4s} {'status':8s} {'mean_vx':>8s} {'err%':>6s} {'Ppos':>8s} {'CoT':>7s} {'duty':>6s}")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['gait']:6s} {r['vx_cmd']:4.1f} {r['status']:8s}")
            continue
        print(
            f"{r['gait']:6s} {r['vx_cmd']:4.1f} {'ok':8s} "
            f"{r['mean_vx']:8.3f} {100*r['vx_err_rel']:5.1f}% "
            f"{r['mean_P_mech_pos']:8.1f} {r['CoT_pos']:7.3f} {r['duty_mean']:6.3f}"
        )
    print(f"\nCSV: {csv_path}")
    print(f"Plots: {out}/*_vs_vx.png")


if __name__ == "__main__":
    main()
