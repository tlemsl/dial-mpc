#!/usr/bin/env python3
"""Plot DIAL-MPC Wolf rollout NPZ (reward, joint kinematics, contact shading).

Reads ``*_rollout.npz`` produced by ``dial-mpc`` (see ``rollout_export.export_rollout_npz``).

Outputs::
  <stem>_reward_vel_time.png — reward + velocity tracking error (subplots)
  <stem>_front_kin_sw.png   — q | q_dot | tau; stance/swing background per foot
  <stem>_back_kin_sw.png
  <stem>_front_dqtau_scatter.png — q_dot vs tau + P90 bars
  <stem>_back_dqtau_scatter.png

Example::

  python3 dial_mpc/scripts/plot_wolf_rollout.py wolf_trot_v40/*_rollout.npz
  python3 dial_mpc/scripts/plot_wolf_rollout.py --dpi 250 --output-dir plots wolf_trot_v40/
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from dial_mpc.utils.wolf_joints import (
    BACK_JOINT_ROWS,
    FRONT_JOINT_ROWS,
    JOINT_FOOT_INDEX,
    JOINT_SHORT,
)

DEFAULT_DPI = 220
# High-contrast stance (green) vs swing (blue); visible on white figure background.
CONTACT_COLOR = "#43a047"
SWING_COLOR = "#90caf9"
CONTACT_ALPHA = 0.38
SWING_ALPHA = 0.42
P90_COLOR = "#c62828"
TRACE_ZORDER = 3


def _short(jname: str) -> str:
    return JOINT_SHORT.get(jname, jname)


def _leg_short(jidx: int, joint_names: Sequence[str]) -> str:
    return _short(joint_names[jidx]).split()[0]


def _finite_mask(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones(arrays[0].shape, dtype=bool)
    for a in arrays:
        mask &= np.isfinite(a)
    return mask


def _resolve_npz(path: Path) -> Path:
    if path.is_file() and path.suffix == ".npz":
        return path
    if path.is_dir():
        candidates = sorted(path.glob("*_rollout.npz"))
        if not candidates:
            raise FileNotFoundError(f"No *_rollout.npz in {path}")
        return candidates[-1]
    raise FileNotFoundError(f"Not a rollout npz or directory: {path}")


def load_rollout(npz_path: Path) -> Tuple[dict, dict]:
    raw = np.load(npz_path, allow_pickle=False)
    if "tau" not in raw:
        raise KeyError(f"{npz_path} has no 'tau' — re-run dial-mpc to regenerate rollout NPZ")

    joint_names = [str(x) for x in raw["joint_names"].tolist()]
    foot_names = [str(x) for x in raw["foot_names"].tolist()]
    jfi = raw["joint_foot_index"].astype(int)

    data = {
        "t": np.asarray(raw["time"], dtype=float),
        "reward": np.asarray(raw["reward"], dtype=float),
        "q": np.asarray(raw["q"], dtype=float),
        "q_dot": np.asarray(raw["q_dot"], dtype=float),
        "tau": np.asarray(raw["tau"], dtype=float),
        "foot_contact": np.asarray(raw["foot_contact"], dtype=bool),
        "dt": float(raw["dt"]) if "dt" in raw else float(np.median(np.diff(raw["time"]))),
    }
    if "vel_track_err" in raw:
        data["vel_track_err"] = np.asarray(raw["vel_track_err"], dtype=float)
        data["vel_body"] = np.asarray(raw["vel_body"], dtype=float)
        data["vel_tar"] = np.asarray(raw["vel_tar"], dtype=float)
        data["vel_err_xy"] = np.asarray(raw["vel_err_xy"], dtype=float)
    else:
        data["vel_track_err"] = None
        data["vel_body"] = None
        data["vel_tar"] = None
        data["vel_err_xy"] = None

    meta = {
        "path": str(npz_path),
        "joint_names": joint_names,
        "foot_names": foot_names,
        "joint_foot_index": jfi,
        "duration_s": float(data["t"][-1] - data["t"][0]) if len(data["t"]) > 1 else 0.0,
        "n_steps": int(data["t"].shape[0]),
        "env_name": str(raw["env_name"]) if "env_name" in raw else "",
        "example_name": str(raw["example_name"]) if "example_name" in raw else "",
    }
    return data, meta


def _contact_spans(t: np.ndarray, contact: np.ndarray) -> list[tuple[float, float, bool]]:
    """Merge contiguous equal-contact samples into [t0, t1, stance] spans."""
    if t.size == 0:
        return []
    if t.size == 1:
        return [(float(t[0]), float(t[0]), bool(contact[0]))]
    dt_med = float(np.median(np.diff(t)))
    half = 0.5 * dt_med
    edges_lo = t - half
    edges_hi = np.concatenate([t[1:] - half, [t[-1] + half]])

    spans: list[tuple[float, float, bool]] = []
    i = 0
    while i < len(contact):
        j = i
        while j + 1 < len(contact) and bool(contact[j + 1]) == bool(contact[i]):
            j += 1
        spans.append((float(edges_lo[i]), float(edges_hi[j]), bool(contact[i])))
        i = j + 1
    return spans


def _shade_contact_regions(ax: plt.Axes, t: np.ndarray, contact: np.ndarray) -> None:
    """Full-height stance/swing bands using axes coordinates (always visible)."""
    ax.set_axisbelow(True)
    for t0, t1, stance in _contact_spans(t, contact):
        color = CONTACT_COLOR if stance else SWING_COLOR
        alpha = CONTACT_ALPHA if stance else SWING_ALPHA
        ax.axvspan(
            t0,
            t1,
            color=color,
            alpha=alpha,
            linewidth=0,
            zorder=0,
            transform=ax.get_xaxis_transform(),
        )


def _contact_legend_handles() -> list[mpatches.Patch]:
    return [
        mpatches.Patch(facecolor=CONTACT_COLOR, alpha=CONTACT_ALPHA, label="stance (foot contact)"),
        mpatches.Patch(facecolor=SWING_COLOR, alpha=SWING_ALPHA, label="swing"),
    ]


def _plot_trace(ax: plt.Axes, t: np.ndarray, y: np.ndarray, color: str = "C0", lw: float = 1.1) -> None:
    mask = _finite_mask(t, y)
    if np.any(mask):
        ax.plot(t[mask], y[mask], color=color, lw=lw, alpha=0.95, zorder=TRACE_ZORDER)


def _plot_reward_vel_time(data: dict, meta: dict, out_path: Path, label: str, dpi: int) -> None:
    t = data["t"]
    r = data["reward"]
    vel_err = data["vel_track_err"]
    vel_body = data["vel_body"]
    vel_tar = data["vel_tar"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 6.2), sharex=True)
    ax_r, ax_v = axes
    fig.suptitle(f"Reward & velocity tracking\n{label}", fontsize=12)

    mask_r = np.isfinite(r)
    ax_r.plot(t[mask_r], r[mask_r], color="C0", lw=1.2, zorder=TRACE_ZORDER)
    ax_r.set_ylabel("reward")
    ax_r.grid(True, alpha=0.25)
    mean_r = float(np.nanmean(r)) if np.any(mask_r) else math.nan
    ax_r.text(0.99, 0.90, f"mean={mean_r:.3f}", transform=ax_r.transAxes, ha="right", va="top", fontsize=9)

    if vel_err is not None and np.any(np.isfinite(vel_err)):
        mask_v = np.isfinite(vel_err)
        ax_v.plot(t[mask_v], vel_err[mask_v], color="C3", lw=1.2, label=r"$|e_{xy}|$", zorder=TRACE_ZORDER)
        if vel_body is not None and vel_tar is not None:
            vb, vt = vel_body[mask_v], vel_tar[mask_v]
            ax_v.plot(t[mask_v], vb[:, 0] - vt[:, 0], color="C1", lw=0.9, alpha=0.8, label=r"$e_x$ [m/s]")
            ax_v.plot(t[mask_v], vb[:, 1] - vt[:, 1], color="C2", lw=0.9, alpha=0.8, label=r"$e_y$ [m/s]")
            ax2 = ax_v.twinx()
            ax2.plot(t[mask_v], vb[:, 0], color="C1", ls="--", lw=0.8, alpha=0.55, label=r"$v_x$ body")
            ax2.plot(t[mask_v], vt[:, 0], color="C1", ls=":", lw=0.8, alpha=0.55, label=r"$v_x$ tar")
            ax2.set_ylabel(r"$v_x$ [m/s]", fontsize=9, color="C1")
            ax2.tick_params(axis="y", labelsize=8, colors="C1")
        rmse = float(np.sqrt(np.mean(vel_err[mask_v] ** 2)))
        ax_v.text(0.99, 0.90, f"RMSE={rmse:.3f} m/s", transform=ax_v.transAxes, ha="right", va="top", fontsize=9)
        ax_v.legend(loc="upper left", fontsize=8, framealpha=0.9)
    else:
        ax_v.text(
            0.5, 0.5, "vel_track_err not in NPZ\nre-run dial-mpc",
            transform=ax_v.transAxes, ha="center", va="center", fontsize=10, color="C3",
        )

    ax_v.set_xlabel("time [s]")
    ax_v.set_ylabel("velocity error [m/s]")
    ax_v.grid(True, alpha=0.25)

    fig.subplots_adjust(left=0.08, right=0.92, top=0.90, bottom=0.08, hspace=0.28)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _plot_kin_sw(
    data: dict,
    meta: dict,
    row_defs: Tuple[Tuple[str, int, int], ...],
    group_label: str,
    out_path: Path,
    label: str,
    dpi: int,
) -> None:
    """One row per joint type; 6 cols = R q | L q | R dq | L dq | R tau | L tau."""
    t = data["t"]
    q = data["q"]
    qd = data["q_dot"]
    tau = data["tau"]
    foot_contact = data["foot_contact"]
    jfi = meta["joint_foot_index"]
    joint_names = meta["joint_names"]

    n = len(row_defs)
    fig, axes = plt.subplots(n, 6, figsize=(20, max(2.8 * n, 5.5)), sharex=True, squeeze=False)
    fig.suptitle(
        f"{group_label} — q | q_dot | tau\n{label}",
        fontsize=12,
    )

    fields = (
        (q, "C0"),
        (q, "C0"),
        (qd, "C1"),
        (qd, "C1"),
        (tau, "C3"),
        (tau, "C3"),
    )

    for row_i, (jtype, j_right, j_left) in enumerate(row_defs):
        for jidx, col in ((j_right, 0), (j_left, 1), (j_right, 2), (j_left, 3), (j_right, 4), (j_left, 5)):
            ax = axes[row_i, col]
            if jidx >= q.shape[1]:
                ax.set_visible(False)
                continue
            ydata, color = fields[col]
            foot_i = int(jfi[jidx]) if jidx < len(jfi) else int(JOINT_FOOT_INDEX[jidx])
            if foot_i < foot_contact.shape[1]:
                _shade_contact_regions(ax, t, foot_contact[:, foot_i])
            _plot_trace(ax, t, ydata[:, jidx], color)
            leg = _leg_short(jidx, joint_names)
            if row_i == 0:
                field_tag = ["q", "q", "dq", "dq", "tau", "tau"][col]
                ax.set_title(f"{leg} {jtype} {field_tag}", fontsize=9)
            ax.grid(True, alpha=0.25, zorder=1)
            ax.tick_params(labelsize=8)

        axes[row_i, 0].set_ylabel(jtype, fontsize=10, fontweight="bold")

    for col in range(6):
        axes[-1, col].set_xlabel("time [s]", fontsize=9)

    fig.legend(
        handles=_contact_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
        fontsize=9,
        framealpha=0.95,
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.90, bottom=0.10, hspace=0.38, wspace=0.28)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _plot_dqtau_scatter(
    data: dict,
    meta: dict,
    row_defs: Tuple[Tuple[str, int, int], ...],
    group_label: str,
    out_path: Path,
    label: str,
    dpi: int,
) -> None:
    """q_dot vs tau scatter; dashed P90 bars on each axis."""
    qd = data["q_dot"]
    tau = data["tau"]
    foot_contact = data["foot_contact"]
    jfi = meta["joint_foot_index"]
    joint_names = meta["joint_names"]

    n = len(row_defs)
    fig, axes = plt.subplots(n, 2, figsize=(12, max(2.8 * n, 5.0)), squeeze=False)
    fig.suptitle(f"{group_label} — $\\dot{{q}}$ vs $\\tau$ (+ P90 bars)\n{label}", fontsize=12)

    for row_i, (jtype, j_right, j_left) in enumerate(row_defs):
        for jidx, col in ((j_right, 0), (j_left, 1)):
            ax = axes[row_i, col]
            if jidx >= qd.shape[1]:
                ax.set_visible(False)
                continue
            x = qd[:, jidx]
            y = tau[:, jidx]
            mask = _finite_mask(x, y)
            foot_i = int(jfi[jidx]) if jidx < len(jfi) else int(JOINT_FOOT_INDEX[jidx])
            if np.any(mask):
                c_stance = foot_contact[mask, foot_i] if foot_i < foot_contact.shape[1] else np.zeros(mask.sum(), dtype=bool)
                if np.any(c_stance):
                    ax.scatter(x[mask][c_stance], y[mask][c_stance], s=8, alpha=0.45, c="#2e7d32", linewidths=0)
                if np.any(~c_stance):
                    ax.scatter(x[mask][~c_stance], y[mask][~c_stance], s=8, alpha=0.40, c="#1565c0", linewidths=0)
                abs_x = np.abs(x[mask])
                abs_y = np.abs(y[mask])
                p90_x = float(np.percentile(abs_x, 90))
                p90_y = float(np.percentile(abs_y, 90))
                for sign in (-1.0, 1.0):
                    ax.axvline(sign * p90_x, color=P90_COLOR, ls="--", lw=1.0, alpha=0.9)
                    ax.axhline(sign * p90_y, color=P90_COLOR, ls="--", lw=1.0, alpha=0.9)
                ax.text(
                    0.98, 0.95,
                    f"P90 |dq|={p90_x:.2f}\nP90 |tau|={p90_y:.1f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color=P90_COLOR,
                )
            leg = _leg_short(jidx, joint_names)
            if row_i == 0:
                ax.set_title(f"{leg} {jtype}", fontsize=10)
            ax.set_xlabel(r"$\dot{q}$ [rad/s]", fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{jtype}\n" + r"$\tau$ [Nm]", fontsize=9, fontweight="bold")
            else:
                ax.set_ylabel(r"$\tau$ [Nm]", fontsize=9)
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=8)

    fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.08, hspace=0.42, wspace=0.30)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _print_summary(data: dict, meta: dict) -> None:
    qd = data["q_dot"]
    tau = data["tau"]
    fc = data["foot_contact"]
    names = meta["joint_names"]
    print(f"rollout: {meta['path']}")
    print(f"steps={meta['n_steps']}  duration={meta['duration_s']:.2f}s  dt={data['dt']:.4f}")
    if meta["example_name"]:
        print(f"example={meta['example_name']}  env={meta['env_name']}")
    if data["vel_track_err"] is not None and np.any(np.isfinite(data["vel_track_err"])):
        ve = data["vel_track_err"]
        m = np.isfinite(ve)
        print(
            f"vel tracking: RMSE={float(np.sqrt(np.mean(ve[m]**2))):.3f} m/s  "
            f"P90={float(np.percentile(ve[m], 90)):.3f} m/s"
        )
    print()
    print(f"{'joint':14s} {'stance%':>8s} {'|dq|p90':>8s} {'|tau|p90':>9s} {'|tau|max':>9s}")
    for i, jname in enumerate(names):
        if i >= tau.shape[1]:
            break
        foot_i = int(meta["joint_foot_index"][i]) if i < len(meta["joint_foot_index"]) else 0
        stance_pct = 100.0 * float(np.mean(fc[:, foot_i])) if foot_i < fc.shape[1] else math.nan
        dq = qd[:, i]
        taui = tau[:, i]
        m = np.isfinite(dq) & np.isfinite(taui)
        p90_dq = float(np.percentile(np.abs(dq[m]), 90)) if np.any(m) else math.nan
        p90_tau = float(np.percentile(np.abs(taui[m]), 90)) if np.any(m) else math.nan
        tmax = float(np.nanmax(np.abs(taui[np.isfinite(taui)]))) if np.any(np.isfinite(taui)) else math.nan
        print(f"{_short(jname):14s} {stance_pct:7.1f}% {p90_dq:8.2f} {p90_tau:9.1f} {tmax:9.1f}")
    print()
    for fi, foot in enumerate(meta["foot_names"]):
        if fi < fc.shape[1]:
            print(f"  foot {foot}: stance {100.0 * np.mean(fc[:, fi]):.1f}%")


def plot_rollout(npz_path: Path, out_dir: Path, stem: str, dpi: int) -> Dict[str, Path]:
    data, meta = load_rollout(npz_path)
    label = (
        f"{npz_path.name}  |  {meta['n_steps']} steps  |  "
        f"{meta['duration_s']:.1f} s"
    )
    if meta["example_name"]:
        label += f"  |  {meta['example_name']}"

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "reward_vel": out_dir / f"{stem}_reward_vel_time.png",
        "front_kin": out_dir / f"{stem}_front_kin_sw.png",
        "back_kin": out_dir / f"{stem}_back_kin_sw.png",
        "front_scatter": out_dir / f"{stem}_front_dqtau_scatter.png",
        "back_scatter": out_dir / f"{stem}_back_dqtau_scatter.png",
    }
    _plot_reward_vel_time(data, meta, paths["reward_vel"], label, dpi)
    _plot_kin_sw(data, meta, FRONT_JOINT_ROWS, "Front legs", paths["front_kin"], label, dpi)
    _plot_kin_sw(data, meta, BACK_JOINT_ROWS, "Back legs", paths["back_kin"], label, dpi)
    _plot_dqtau_scatter(data, meta, FRONT_JOINT_ROWS, "Front legs", paths["front_scatter"], label, dpi)
    _plot_dqtau_scatter(data, meta, BACK_JOINT_ROWS, "Back legs", paths["back_scatter"], label, dpi)
    return paths


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "rollout",
        nargs="?",
        default="wolf_trot_v40",
        help="*_rollout.npz file or output directory (default: wolf_trot_v40)",
    )
    p.add_argument("--out-dir", default="", help="PNG output directory (default: next to npz)")
    p.add_argument("--stem", default="", help="Output filename stem (default: npz stem sans _rollout)")
    p.add_argument("--dpi", type=int, default=DEFAULT_DPI, help=f"PNG DPI (default: {DEFAULT_DPI})")
    p.add_argument("--show", action="store_true", help="Display saved PNGs")
    args = p.parse_args()

    npz_path = _resolve_npz(Path(args.rollout).expanduser())
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else npz_path.parent
    stem = args.stem or npz_path.name.replace("_rollout.npz", "").replace(".npz", "")

    data, meta = load_rollout(npz_path)
    _print_summary(data, meta)
    paths = plot_rollout(npz_path, out_dir, stem, dpi=args.dpi)
    for key, path in paths.items():
        print(f"wrote {key}: {path}  ({path.stat().st_size // 1024} KiB)")

    if args.show:
        matplotlib.use("TkAgg")
        for path in paths.values():
            img = plt.imread(path)
            plt.figure(figsize=(12, 8))
            plt.imshow(img)
            plt.axis("off")
        plt.show()

    return 0


if __name__ == "__main__":
    sys.exit(main())
