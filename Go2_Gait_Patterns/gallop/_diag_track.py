#!/usr/bin/env python3
"""Gallop velocity + gait tracking diagnostics from rollout NPZ / states.npy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# gallop built-ins (unitree_go2_env)
DUTY = 0.3
CADENCE = 3.5
AMP = 0.10
# feet order FL, FR, RL, RR
PHASES = np.array([0.0, 0.05, 0.4, 0.35], dtype=np.float64)
FOOT_R = 0.0175


def ramp_up_time_for_vx(vx: float) -> float:
    """Exclude [0, ramp) from mean/err — same table as generate_vx_grid.py."""
    if vx <= 0.8 + 1e-9:
        return 1.0
    if vx <= 1.4 + 1e-9:
        return 2.0
    return 3.0


def ramp_up_from_yaml(run_dir: Path) -> float | None:
    name = run_dir.name
    for yml in run_dir.parent.glob("*.yaml"):
        try:
            text = yml.read_text(encoding="utf-8")
        except OSError:
            continue
        if f"output_dir: {name}" not in text and f"output_dir:{name}" not in text:
            if not (name.startswith("run_vx") and yml.stem.endswith(name.replace("run_", ""))):
                continue
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("ramp_up_time:"):
                return float(s.split(":", 1)[1].strip())
    return None


def foot_step_height(duty_ratio, cadence, amplitude, phases, time):
    """NumPy port of dial_mpc.utils.function_utils.get_foot_step."""
    t = time * 2.0 * np.pi * cadence + np.pi
    heights = []
    for ph in phases:
        footphase = 2.0 * np.pi * ph
        angle = (t + np.pi - footphase) % (2.0 * np.pi) - np.pi
        if duty_ratio < 1:
            angle = angle * 0.5 / (1.0 - duty_ratio)
        clipped = np.clip(angle, -np.pi / 2, np.pi / 2)
        value = np.cos(clipped) if duty_ratio < 1 else 0.0
        final = np.where(np.abs(value) >= 1e-6, np.abs(value), 0.0)
        heights.append(amplitude * final)
    return np.stack(heights, axis=-1)  # (T, 4)


def z_feet_from_states(states_path: Path, model_path: Path) -> np.ndarray:
    import mujoco

    data = np.load(states_path)
    # row: [step, qpos(19), qvel(18), ctrl(12)]
    nq, nu = 19, 12
    nv = 18
    qpos = data[:, 1 : 1 + nq]
    model = mujoco.MjModel.from_xml_path(str(model_path))
    d = mujoco.MjData(model)
    site_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n)
        for n in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
    ]
    assert all(i >= 0 for i in site_ids)
    out = np.zeros((qpos.shape[0], 4), dtype=np.float64)
    for i in range(qpos.shape[0]):
        d.qpos[:] = qpos[i]
        mujoco.mj_forward(model, d)
        for j, sid in enumerate(site_ids):
            out[i, j] = d.site_xpos[sid, 2]
    return out


def analyze_one(run_dir: Path, model_path: Path, vx_cmd: float):
    rolls = sorted(run_dir.glob("*_rollout.npz"))
    mets = sorted(run_dir.glob("*_metrics.npz"))
    if not rolls:
        return None
    r = np.load(rolls[-1])
    m = np.load(mets[-1]) if mets else None
    t = np.asarray(r["time"], dtype=np.float64)
    vel_body = np.asarray(r["vel_body"], dtype=np.float64)
    fc = np.asarray(r["foot_contact"], dtype=bool)
    reward = np.asarray(r["reward"], dtype=np.float64)

    # Mean / err% only after ramp_up_time (not during velocity ramp).
    ramp = ramp_up_from_yaml(run_dir)
    if ramp is None:
        ramp = ramp_up_time_for_vx(vx_cmd)
    steady_t0 = float(ramp)

    st = t >= steady_t0
    if not np.any(st):
        st = np.ones_like(t, dtype=bool)
    vx = vel_body[st, 0]
    vx_err = vx - vx_cmd
    mean_vx = float(np.nanmean(vx))
    rmse_vx = float(np.sqrt(np.nanmean(vx_err**2)))
    mean_abs_err = float(np.nanmean(np.abs(vx_err)))
    rel_err = abs(mean_vx - vx_cmd) / max(vx_cmd, 1e-6)

    # gait target height
    z_tar = foot_step_height(DUTY, CADENCE, AMP, PHASES, t)  # absolute swing lift target
    # actual foot z via MuJoCo
    stem = rolls[-1].name.replace("_rollout.npz", "")
    states = run_dir / f"{stem}_states.npy"
    if states.is_file():
        z = z_feet_from_states(states, model_path)
        # reward_gaits uses z_feet (world z) vs z_feet_tar from get_foot_step
        # In env, z_feet_tar is the *lift profile* (0..amp), NOT world z.
        # And reward is ((z_tar - z_feet)/0.05)^2 — so it compares world z to lift profile
        # which is a bit odd but matches env. Use same formula.
        gait_term = -np.sum(((z_tar - z) / 0.05) ** 2, axis=1)
        gait_mse = np.mean(((z_tar[st] - z[st]) / 0.05) ** 2)
        mean_gait_rew = float(np.mean(gait_term[st]))
    else:
        gait_mse = float("nan")
        mean_gait_rew = float("nan")
        z = None

    # contact vs expected swing: expect contact when z_tar ~ 0
    swing = z_tar[st] > 0.02
    # stance expected when not swinging
    stance_exp = ~swing
    contact_match = (fc[st] == stance_exp).mean()
    duty = fc[st].mean(axis=0)

    # front pair almost sync (phases 0 and 0.05), rear at 0.35/0.4
    front_both = (fc[st, 0] & fc[st, 1]).mean()
    rear_both = (fc[st, 2] & fc[st, 3]).mean()
    flight = (~(fc[st, 0] | fc[st, 1] | fc[st, 2] | fc[st, 3])).mean()

    return dict(
        vx_cmd=vx_cmd,
        mean_vx=mean_vx,
        rel_err=rel_err,
        rmse_vx=rmse_vx,
        mean_abs_err=mean_abs_err,
        mean_gait_rew=mean_gait_rew,
        gait_mse=float(gait_mse),
        contact_match=float(contact_match),
        duty=duty,
        duty_mean=float(duty.mean()),
        front_both=float(front_both),
        rear_both=float(rear_both),
        flight=float(flight),
        mean_reward=float(np.mean(reward[st])),
        steady_t0=steady_t0,
    )


def main():
    root = Path(__file__).resolve().parent
    mpc = root.parents[1]
    model = mpc / "dial_mpc/models/unitree_go2/mjx_scene_force.xml"
    if not model.is_file():
        # scene includes robot; need full path with assets
        model = mpc / "dial_mpc/models/unitree_go2/mjx_go2_force.xml"

    print(
        f"{'vx*':>4} {'mvx':>6} {'err%':>5} {'rmse':>6} "
        f"{'gaitR':>8} {'gMSE':>7} {'cMatch':>6} "
        f"{'duty':>5} {'fly':>5} {'Fboth':>5} {'Rboth':>5}"
    )
    rows = []
    for vx in [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0]:
        d = root / f"run_vx{vx:.1f}"
        row = analyze_one(d, model, vx)
        if row is None:
            print(f"{vx:4.1f} MISSING")
            continue
        rows.append(row)
        print(
            f"{vx:4.1f} {row['mean_vx']:6.3f} {100*row['rel_err']:5.1f} {row['rmse_vx']:6.3f} "
            f"{row['mean_gait_rew']:8.2f} {row['gait_mse']:7.2f} {row['contact_match']:6.2f} "
            f"{row['duty_mean']:5.2f} {row['flight']:5.2f} {row['front_both']:5.2f} {row['rear_both']:5.2f}"
        )
        print(
            f"      duty FL/FR/RL/RR={[round(x,2) for x in row['duty']]} "
            f"steady_t0={row['steady_t0']:.2f} mean_rew={row['mean_reward']:.3f}"
        )

    print("\nNotes:")
    print("  mean_vx / err% / rmse use t >= ramp_up_time only (1s/2s/3s by vx band)")
    print("  err% = |mean_vx - vx*| / vx*")
    print("  gaitR = mean env-style reward_gaits (unweighted); closer to 0 is better")
    print("  gMSE = mean ((z_tar - z_foot)/0.05)^2 over feet/time")
    print("  cMatch = fraction feet matching expected stance from swing schedule")
    print(f"  gallop schedule: duty={DUTY}, cadence={CADENCE} Hz, amp={AMP}, phases={PHASES.tolist()}")


if __name__ == "__main__":
    main()
