"""Export DIAL-MPC rollout trajectories to NPZ for post-analysis."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from dial_mpc.utils.go2_joints import (
    GO2_ETA,
    GO2_FOOT_NAMES,
    GO2_GEAR_RATIO_N,
    GO2_JOINT_FOOT_INDEX,
    GO2_JOINT_NAMES,
    GO2_KNEE_EXTRA_GEAR,
    GO2_MASS_KG,
    GO2_MOTOR_KM,
    GO2_MOTOR_KT,
    GO2_MOTOR_R,
    go2_joint_gear_ratios,
)
from dial_mpc.utils.wolf_joints import FOOT_NAMES, JOINT_FOOT_INDEX, WOLF_JOINT_NAMES


def default_ramp_up_time(vx: float) -> float:
    """Match Go2_Gait_Patterns/generate_vx_grid.py speed-dependent ramp.

    Steady-window metrics (mean_vx, CoT, err%) must exclude [0, ramp_up_time).
    """
    if not np.isfinite(vx):
        return 1.0
    if vx <= 0.8 + 1e-9:
        return 1.0
    if vx <= 1.4 + 1e-9:
        return 2.0
    return 3.0


def _pipeline_qpos(pipeline_state: Any) -> np.ndarray:
    q = getattr(pipeline_state, "qpos", getattr(pipeline_state, "q", None))
    if q is None:
        raise AttributeError("pipeline_state has no qpos/q")
    return np.asarray(q, dtype=np.float64)


def _pipeline_qvel(pipeline_state: Any) -> np.ndarray:
    qd = getattr(pipeline_state, "qvel", getattr(pipeline_state, "qd", None))
    if qd is None:
        raise AttributeError("pipeline_state has no qvel/qd")
    return np.asarray(qd, dtype=np.float64)


def _pipeline_ctrl(pipeline_state: Any, nu: int) -> np.ndarray:
    ctrl = getattr(pipeline_state, "ctrl", None)
    if ctrl is None:
        return np.full(nu, np.nan, dtype=np.float64)
    return np.asarray(ctrl, dtype=np.float64)


def _foot_contact_from_state(state: Any, n_feet: int = 4) -> np.ndarray:
    info = getattr(state, "info", {})
    if "foot_contact" in info:
        return np.asarray(info["foot_contact"], dtype=bool)
    if "last_contact" in info:
        return np.asarray(info["last_contact"], dtype=bool)
    return np.zeros(n_feet, dtype=bool)


def _vel_from_state(state: Any) -> tuple[np.ndarray, np.ndarray]:
    info = getattr(state, "info", {})
    vb = np.full(3, np.nan, dtype=np.float64)
    vt = np.full(3, np.nan, dtype=np.float64)
    if "vel_body" in info:
        vb = np.asarray(info["vel_body"], dtype=np.float64).reshape(-1)[:3]
    if "vel_tar" in info:
        vt = np.asarray(info["vel_tar"], dtype=np.float64).reshape(-1)[:3]
    return vb, vt


def resolve_robot_naming(
    env_name: str, nu: int
) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[int, ...]]:
    name = (env_name or "").lower()
    if "go2" in name:
        return GO2_JOINT_NAMES[:nu], GO2_FOOT_NAMES, GO2_JOINT_FOOT_INDEX[:nu]
    return WOLF_JOINT_NAMES[:nu], FOOT_NAMES, JOINT_FOOT_INDEX[:nu]


def compute_power_metrics(
    tau: np.ndarray,
    q_dot: np.ndarray,
    vel_body: np.ndarray,
    foot_contact: np.ndarray,
    time: np.ndarray,
    *,
    dt: float,
    mass_kg: float = GO2_MASS_KG,
    g: float = 9.81,
    motor_kt: float = GO2_MOTOR_KT,
    motor_r: float = GO2_MOTOR_R,
    motor_km: float = GO2_MOTOR_KM,
    gear_ratio_n: float = GO2_GEAR_RATIO_N,
    knee_extra_gear: float = GO2_KNEE_EXTRA_GEAR,
    eta: float = GO2_ETA,
    steady_t0: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Derive battery-proxy fields for the five analysis groups.

    1) Mechanical power: P_j=τ q̇, P_mech_pos / P_mech_abs
    2) Electrical losses (Go2): P_elec = Σ (τ_j / (K_M N_j))²
       N_j = N_act (hip/thigh) or N_act·N_extra (calf extra gear)
    3) Cost of Transport over steady window
    4) τ–ω usage: |τ|,|q̇| percentiles + quadrant fractions
    5) Cycle: per-foot duty, swing |q̇|, peak-τ timing
    """
    tau = np.asarray(tau, dtype=np.float64)
    q_dot = np.asarray(q_dot, dtype=np.float64)
    vel_body = np.asarray(vel_body, dtype=np.float64)
    foot_contact = np.asarray(foot_contact, dtype=bool)
    time = np.asarray(time, dtype=np.float64)

    p_joint = tau * q_dot
    p_mech_pos = np.sum(np.maximum(p_joint, 0.0), axis=1)
    p_mech_abs = np.sum(np.abs(p_joint), axis=1)

    # P_Elec^Losses = (τ_motor / K_M)² = (τ_joint / (K_M N_j))² per joint.
    # Hip/thigh: N_j = N_act. Calf: N_j = N_act · N_extra (post-actuator gear).
    km = float(motor_km)
    n_gear = float(gear_ratio_n)
    n_extra = float(knee_extra_gear)
    n_per_joint = np.asarray(go2_joint_gear_ratios(n_gear, n_extra), dtype=np.float64)
    nu = int(tau.shape[1]) if tau.ndim == 2 else 0
    if nu > 0 and n_per_joint.shape[0] != nu:
        # Non-Go2 (e.g. Wolf): uniform actuator gear.
        n_per_joint = np.full(nu, n_gear, dtype=np.float64)
    kt_hip = km * n_gear if (km > 0.0 and n_gear > 0.0) else float(motor_kt)
    kt_per_joint = km * n_per_joint if km > 0.0 else np.full_like(n_per_joint, float(motor_kt))
    i_est = tau / np.maximum(kt_per_joint, 1e-12)
    p_elec = np.sum(i_est**2, axis=1)  # Σ (τ/(K_M N_j))²
    p_joule = p_elec  # alias: copper-loss proxy (R≡1 in this formula)
    p_batt_eta = p_mech_pos / max(float(eta), 1e-9)
    _ = motor_r  # unused under losses formula; retained for CLI/NPZ compat

    # Quadrants in (q̇, τ) plane per sample/joint
    drive = p_joint > 0.0
    brake = p_joint < 0.0
    q1 = (q_dot > 0.0) & (tau > 0.0)
    q2 = (q_dot < 0.0) & (tau > 0.0)
    q3 = (q_dot < 0.0) & (tau < 0.0)
    q4 = (q_dot > 0.0) & (tau < 0.0)

    steady = time >= float(steady_t0)
    if not np.any(steady):
        steady = np.ones_like(time, dtype=bool)

    vx = vel_body[:, 0]
    vx_ok = steady & np.isfinite(vx)
    mean_vx = float(np.nanmean(vx[vx_ok])) if np.any(vx_ok) else float("nan")
    mean_p_pos = float(np.mean(p_mech_pos[steady]))
    mean_p_abs = float(np.mean(p_mech_abs[steady]))
    mean_p_elec = float(np.mean(p_elec[steady]))
    mean_p_batt = float(np.mean(p_batt_eta[steady]))
    weight = float(mass_kg) * float(g)
    denom = weight * mean_vx if np.isfinite(mean_vx) and abs(mean_vx) > 1e-6 else float("nan")

    cot_pos = mean_p_pos / denom if np.isfinite(denom) else float("nan")
    cot_abs = mean_p_abs / denom if np.isfinite(denom) else float("nan")
    cot_elec = mean_p_elec / denom if np.isfinite(denom) else float("nan")
    cot_batt_eta = mean_p_batt / denom if np.isfinite(denom) else float("nan")

    abs_tau = np.abs(tau)
    abs_qd = np.abs(q_dot)
    n = max(int(tau.shape[0]), 1)

    # Peak |τ| timing + swing mean |q̇| per joint
    peak_tau = np.nanmax(abs_tau, axis=0)
    peak_tau_idx = np.nanargmax(abs_tau, axis=0)
    peak_tau_time = time[peak_tau_idx]

    duty_ratio = (
        np.mean(foot_contact.astype(np.float64), axis=0)
        if foot_contact.size
        else np.zeros(4, dtype=np.float64)
    )

    return {
        "P_joint": p_joint,
        "P_mech_pos": p_mech_pos,
        "P_mech_abs": p_mech_abs,
        "I_est": i_est,
        "P_joule": p_joule,
        "P_elec": p_elec,
        "P_batt_eta": p_batt_eta,
        "drive_mask": drive,
        "brake_mask": brake,
        "quad_q1": q1,
        "quad_q2": q2,
        "quad_q3": q3,
        "quad_q4": q4,
        "frac_drive": np.asarray(np.mean(drive), dtype=np.float64),
        "frac_brake": np.asarray(np.mean(brake), dtype=np.float64),
        "frac_q1": np.asarray(np.mean(q1), dtype=np.float64),
        "frac_q2": np.asarray(np.mean(q2), dtype=np.float64),
        "frac_q3": np.asarray(np.mean(q3), dtype=np.float64),
        "frac_q4": np.asarray(np.mean(q4), dtype=np.float64),
        "tau_abs_p90": np.percentile(abs_tau, 90, axis=0),
        "tau_abs_max": np.nanmax(abs_tau, axis=0),
        "qdot_abs_p90": np.percentile(abs_qd, 90, axis=0),
        "qdot_abs_max": np.nanmax(abs_qd, axis=0),
        "duty_ratio": duty_ratio.astype(np.float64),
        "peak_tau": peak_tau,
        "peak_tau_time": peak_tau_time,
        "peak_tau_idx": peak_tau_idx.astype(np.int32),
        "mean_vx_steady": np.asarray(mean_vx, dtype=np.float64),
        "mean_P_mech_pos": np.asarray(mean_p_pos, dtype=np.float64),
        "mean_P_mech_abs": np.asarray(mean_p_abs, dtype=np.float64),
        "mean_P_elec": np.asarray(mean_p_elec, dtype=np.float64),
        "mean_P_batt_eta": np.asarray(mean_p_batt, dtype=np.float64),
        "CoT_pos": np.asarray(cot_pos, dtype=np.float64),
        "CoT_abs": np.asarray(cot_abs, dtype=np.float64),
        "CoT_elec": np.asarray(cot_elec, dtype=np.float64),
        "CoT_batt_eta": np.asarray(cot_batt_eta, dtype=np.float64),
        "steady_mask": steady,
        "mass_kg": np.asarray(mass_kg, dtype=np.float64),
        "g": np.asarray(g, dtype=np.float64),
        "motor_kt": np.asarray(kt_hip, dtype=np.float64),
        "motor_kt_per_joint": np.asarray(kt_per_joint, dtype=np.float64),
        "motor_km": np.asarray(km, dtype=np.float64),
        "gear_ratio_n": np.asarray(n_gear, dtype=np.float64),
        "knee_extra_gear": np.asarray(n_extra, dtype=np.float64),
        "gear_ratio_per_joint": np.asarray(n_per_joint, dtype=np.float64),
        "motor_r": np.asarray(motor_r, dtype=np.float64),
        "eta": np.asarray(eta, dtype=np.float64),
        "steady_t0": np.asarray(steady_t0, dtype=np.float64),
        "dt": np.asarray(dt, dtype=np.float64),
        "n_steps": np.asarray(n, dtype=np.int32),
    }


def _swing_mean_abs_qdot(
    q_dot: np.ndarray, foot_contact: np.ndarray, joint_foot_index: Sequence[int]
) -> np.ndarray:
    abs_qd = np.abs(q_dot)
    out = np.full(q_dot.shape[1], np.nan, dtype=np.float64)
    for j, fidx in enumerate(joint_foot_index):
        if j >= abs_qd.shape[1] or fidx >= foot_contact.shape[1]:
            continue
        swing = ~foot_contact[:, fidx]
        if np.any(swing):
            out[j] = float(np.mean(abs_qd[swing, j]))
    return out


def export_rollout_npz(
    output_path: str,
    states: Sequence[Any],
    rewards: Sequence[float],
    *,
    dt: float,
    nu: int,
    env_name: str = "",
    example_name: str = "",
    joint_names: Sequence[str] | None = None,
    foot_names: Sequence[str] | None = None,
    joint_foot_index: Sequence[int] | None = None,
    gait: str = "",
    default_vx: float = float("nan"),
    mass_kg: float = GO2_MASS_KG,
    motor_kt: float = GO2_MOTOR_KT,
    motor_r: float = GO2_MOTOR_R,
    motor_km: float = GO2_MOTOR_KM,
    gear_ratio_n: float = GO2_GEAR_RATIO_N,
    knee_extra_gear: float = GO2_KNEE_EXTRA_GEAR,
    eta: float = GO2_ETA,
    steady_t0: float = 1.0,
    include_power_metrics: bool = True,
) -> str:
    """Write time, reward, q, q_dot, tau, foot_contact, vel tracking (+ power metrics) to NPZ."""
    if not states:
        raise ValueError("empty rollout")

    if joint_names is None or foot_names is None or joint_foot_index is None:
        jn, fn, jfi = resolve_robot_naming(env_name, nu)
        joint_names = joint_names or jn
        foot_names = foot_names or fn
        joint_foot_index = joint_foot_index or jfi

    joint_names = tuple(joint_names)
    foot_names = tuple(foot_names)
    joint_foot_index = tuple(joint_foot_index)

    t_arr = np.arange(len(states), dtype=np.float64) * float(dt)
    reward = np.asarray(rewards, dtype=np.float64)

    q_list = []
    qd_list = []
    tau_list = []
    foot_list = []
    vel_body_list = []
    vel_tar_list = []
    for state in states:
        ps = state.pipeline_state
        q_all = _pipeline_qpos(ps)
        qd_all = _pipeline_qvel(ps)
        q_list.append(q_all[7 : 7 + nu])
        qd_list.append(qd_all[6 : 6 + nu])
        tau_list.append(_pipeline_ctrl(ps, nu))
        foot_list.append(_foot_contact_from_state(state, len(foot_names)))
        vb, vt = _vel_from_state(state)
        vel_body_list.append(vb)
        vel_tar_list.append(vt)

    q = np.stack(q_list, axis=0)
    q_dot = np.stack(qd_list, axis=0)
    foot_contact = np.stack(foot_list, axis=0)
    tau = np.stack(tau_list, axis=0)
    vel_body = np.stack(vel_body_list, axis=0)
    vel_tar = np.stack(vel_tar_list, axis=0)
    vel_err_xy = vel_body[:, :2] - vel_tar[:, :2]
    vel_track_err = np.linalg.norm(vel_err_xy, axis=1)

    payload: Dict[str, Any] = dict(
        time=t_arr,
        reward=reward,
        q=q,
        q_dot=q_dot,
        tau=tau,
        foot_contact=foot_contact,
        vel_body=vel_body,
        vel_tar=vel_tar,
        vel_err_xy=vel_err_xy,
        vel_track_err=vel_track_err,
        dt=np.float64(dt),
        joint_names=np.asarray(joint_names),
        foot_names=np.asarray(foot_names),
        joint_foot_index=np.asarray(joint_foot_index, dtype=np.int32),
        env_name=np.asarray(env_name),
        example_name=np.asarray(example_name),
        gait=np.asarray(gait),
        default_vx=np.float64(default_vx),
    )

    if include_power_metrics:
        metrics = compute_power_metrics(
            tau,
            q_dot,
            vel_body,
            foot_contact,
            t_arr,
            dt=float(dt),
            mass_kg=mass_kg,
            motor_kt=motor_kt,
            motor_r=motor_r,
            motor_km=motor_km,
            gear_ratio_n=gear_ratio_n,
            knee_extra_gear=knee_extra_gear,
            eta=eta,
            steady_t0=steady_t0,
        )
        metrics["swing_mean_abs_qdot"] = _swing_mean_abs_qdot(
            q_dot, foot_contact, joint_foot_index
        )
        payload.update(metrics)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(output_path, **payload)
    return output_path


def enrich_rollout_npz_file(
    npz_path: str,
    *,
    output_path: Optional[str] = None,
    vel_body: Optional[np.ndarray] = None,
    joint_names: Optional[Sequence[str]] = None,
    foot_names: Optional[Sequence[str]] = None,
    joint_foot_index: Optional[Sequence[int]] = None,
    gait: str = "",
    default_vx: float = float("nan"),
    mass_kg: float = GO2_MASS_KG,
    motor_kt: float = GO2_MOTOR_KT,
    motor_r: float = GO2_MOTOR_R,
    motor_km: float = GO2_MOTOR_KM,
    gear_ratio_n: float = GO2_GEAR_RATIO_N,
    knee_extra_gear: float = GO2_KNEE_EXTRA_GEAR,
    eta: float = GO2_ETA,
    steady_t0: float = 1.0,
) -> str:
    """Recompute / attach power metrics onto an existing ``*_rollout.npz``."""
    raw = dict(np.load(npz_path, allow_pickle=True))
    tau = np.asarray(raw["tau"], dtype=np.float64)
    q_dot = np.asarray(raw["q_dot"], dtype=np.float64)
    time = np.asarray(raw["time"], dtype=np.float64)
    dt = float(np.asarray(raw.get("dt", time[1] - time[0] if len(time) > 1 else 0.02)))
    foot_contact = np.asarray(raw["foot_contact"], dtype=bool)
    vb = np.asarray(vel_body if vel_body is not None else raw["vel_body"], dtype=np.float64)

    env_name = str(raw.get("env_name", ""))
    nu = int(tau.shape[1])
    jn, fn, jfi = resolve_robot_naming(env_name, nu)
    if joint_names is not None:
        jn = tuple(joint_names)
    if foot_names is not None:
        fn = tuple(foot_names)
    if joint_foot_index is not None:
        jfi = tuple(joint_foot_index)

    # Fix mislabeled Wolf names on older Go2 exports.
    old_names = [str(x) for x in np.asarray(raw.get("joint_names", [])).tolist()]
    if "go2" in env_name.lower() or (
        old_names and old_names[0].startswith("HAA_") and nu == 12
    ):
        jn, fn, jfi = GO2_JOINT_NAMES[:nu], GO2_FOOT_NAMES, GO2_JOINT_FOOT_INDEX[:nu]

    gait_s = gait or str(raw.get("gait", ""))
    dvx = default_vx
    if not np.isfinite(dvx) and "default_vx" in raw:
        dvx = float(np.asarray(raw["default_vx"]))

    metrics = compute_power_metrics(
        tau,
        q_dot,
        vb,
        foot_contact,
        time,
        dt=dt,
        mass_kg=mass_kg,
        motor_kt=motor_kt,
        motor_r=motor_r,
        motor_km=motor_km,
        gear_ratio_n=gear_ratio_n,
        knee_extra_gear=knee_extra_gear,
        eta=eta,
        steady_t0=steady_t0,
    )
    metrics["swing_mean_abs_qdot"] = _swing_mean_abs_qdot(q_dot, foot_contact, jfi)

    out = dict(raw)
    out["vel_body"] = vb
    if np.isfinite(vb).any() and "vel_tar" in out:
        vt = np.asarray(out["vel_tar"], dtype=np.float64)
        out["vel_err_xy"] = vb[:, :2] - vt[:, :2]
        out["vel_track_err"] = np.linalg.norm(out["vel_err_xy"], axis=1)
    out["joint_names"] = np.asarray(jn)
    out["foot_names"] = np.asarray(fn)
    out["joint_foot_index"] = np.asarray(jfi, dtype=np.int32)
    out["gait"] = np.asarray(gait_s)
    out["default_vx"] = np.float64(dvx)
    out.update(metrics)

    dest = output_path or npz_path.replace("_rollout.npz", "_metrics.npz")
    if dest == npz_path:
        dest = npz_path  # in-place enrich of rollout
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    # numpy savez can't take object None; strip non-arrays
    clean = {k: v for k, v in out.items() if v is not None}
    np.savez_compressed(dest, **clean)
    return dest
