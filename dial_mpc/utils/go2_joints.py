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
# (Kt·40A≈25.5 Nm ≈ τ_max → datasheet Kt is output/joint-side).
# Motor-side: K_M = Kt_joint / N.  P_elec^Losses = Σ (τ_j / (K_M N))² = Σ I_j².
GO2_MASS_KG: float = 15.0
GO2_GEAR_RATIO_N: float = 6.33
GO2_MOTOR_KT_JOINT: float = 0.63895  # Nm/A at joint (Unitree datasheet)
GO2_MOTOR_KM: float = GO2_MOTOR_KT_JOINT / GO2_GEAR_RATIO_N  # ≈0.10094 Nm/A
# Legacy aliases (analyze CLI / older NPZ keys).
GO2_MOTOR_KT: float = GO2_MOTOR_KT_JOINT
GO2_MOTOR_R: float = 1.0  # unused in P_elec^Losses = (τ/(KM N))²; kept for NPZ compat
GO2_ETA: float = 0.8  # P_batt ≈ P_mech / eta
