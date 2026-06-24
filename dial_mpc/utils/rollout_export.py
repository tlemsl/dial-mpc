"""Export DIAL-MPC rollout trajectories to NPZ for post-analysis."""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np

from dial_mpc.utils.wolf_joints import FOOT_NAMES, JOINT_FOOT_INDEX, WOLF_JOINT_NAMES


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
) -> str:
    """Write time, reward, q, q_dot, tau, foot_contact, vel tracking to NPZ."""
    if not states:
        raise ValueError("empty rollout")

    joint_names = tuple(joint_names or WOLF_JOINT_NAMES[:nu])
    foot_names = tuple(foot_names or FOOT_NAMES)
    joint_foot_index = tuple(joint_foot_index or JOINT_FOOT_INDEX[:nu])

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

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(
        output_path,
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
    )
    return output_path
