"""Unitree Go2 joint / foot naming for DIAL-MPC rollout export.

Actuator order matches ``mjx_go2_force.xml``: FR → FL → RR → RL.
"""

from __future__ import annotations

from typing import Tuple

# MJCF actuator order (12 DoF).
GO2_JOINT_NAMES: Tuple[str, ...] = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)

# Matches UnitreeGo2Env feet_site order: FL, FR, RL, RR.
GO2_FOOT_NAMES: Tuple[str, ...] = ("FL", "FR", "RL", "RR")

# Foot index into GO2_FOOT_NAMES for each actuator row.
GO2_JOINT_FOOT_INDEX: Tuple[int, ...] = (
    1,
    1,
    1,  # FR
    0,
    0,
    0,  # FL
    3,
    3,
    3,  # RR
    2,
    2,
    2,  # RL
)

# Battery / motor proxy — Unitree GO-M8010-6 (Go2 joint actuator).
# Datasheet: Kt_joint=0.63895 Nm/A, N=6.33, τ_max=23.7 Nm, I_max=40 A
# (Kt·40A≈25.5 Nm ≈ τ_max → datasheet Kt is actuator-output / hip·thigh joint-side).
# Calf (knee) has an extra gear after the actuator: MJCF/URDF τ_max calf=45.43 Nm
# vs hip/thigh=23.7 Nm → N_extra = 45.43/23.7 ≈ 1.916.
# Per joint: N_j = N_act (hip/thigh) or N_act·N_extra (calf).
# Motor-side K_M = Kt_hip / N_act.  P_elec^Losses = Σ (τ_j / (K_M N_j))² = Σ I_j².
GO2_MASS_KG: float = 15.0
GO2_GEAR_RATIO_N: float = 6.33  # actuator planetary only
GO2_ACTUATOR_TAU_MAX: float = 23.7  # Nm at actuator output (= hip/thigh joint)
GO2_CALF_TAU_MAX: float = 45.43  # Nm at calf joint (mjx_go2_force.xml knee ctrlrange)
GO2_KNEE_EXTRA_GEAR: float = GO2_CALF_TAU_MAX / GO2_ACTUATOR_TAU_MAX  # ≈1.916
GO2_MOTOR_KT_JOINT: float = 0.63895  # Nm/A at hip/thigh joint (Unitree datasheet)
GO2_MOTOR_KM: float = GO2_MOTOR_KT_JOINT / GO2_GEAR_RATIO_N  # ≈0.10094 Nm/A
# Legacy aliases (analyze CLI / older NPZ keys).
GO2_MOTOR_KT: float = GO2_MOTOR_KT_JOINT
GO2_MOTOR_R: float = 1.0  # unused in P_elec^Losses = (τ/(KM N_j))²; kept for NPZ compat
GO2_ETA: float = 0.8  # P_batt ≈ P_mech / eta


def go2_joint_gear_ratios(
    n_act: float = GO2_GEAR_RATIO_N,
    n_knee_extra: float = GO2_KNEE_EXTRA_GEAR,
) -> Tuple[float, ...]:
    """Total reduction motor→joint for each of the 12 DoF (MJCF actuator order)."""
    n_hip = float(n_act)
    n_calf = float(n_act) * float(n_knee_extra)
    out = []
    for name in GO2_JOINT_NAMES:
        out.append(n_calf if "calf" in name else n_hip)
    return tuple(out)
