"""Wolf joint / foot naming for DIAL-MPC rollout export and plots."""

from __future__ import annotations

from typing import Tuple

# Brax/MJCF actuator order in WolfEnv (FL → FR → BL → BR).
WOLF_JOINT_NAMES: Tuple[str, ...] = (
    "HAA_front_left_joint",
    "HFE_front_left_joint",
    "KFE_front_left_joint",
    "HAA_front_right_joint",
    "HFE_front_right_joint",
    "KFE_front_right_joint",
    "HAA_back_left_joint",
    "HFE_back_left_joint",
    "KFE_back_left_joint",
    "AFE_back_left_joint",
    "HAA_back_right_joint",
    "HFE_back_right_joint",
    "KFE_back_right_joint",
    "AFE_back_right_joint",
)

FOOT_NAMES: Tuple[str, ...] = ("FL", "FR", "BL", "BR")

# Foot index (0=FL, 1=FR, 2=BL, 3=BR) for each joint row in WOLF_JOINT_NAMES.
JOINT_FOOT_INDEX: Tuple[int, ...] = (
    0, 0, 0,
    1, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
)

JOINT_SHORT = {
    "HAA_front_left_joint": "FL HAA",
    "HFE_front_left_joint": "FL HFE",
    "KFE_front_left_joint": "FL KFE",
    "HAA_front_right_joint": "FR HAA",
    "HFE_front_right_joint": "FR HFE",
    "KFE_front_right_joint": "FR KFE",
    "HAA_back_left_joint": "BL HAA",
    "HFE_back_left_joint": "BL HFE",
    "KFE_back_left_joint": "BL KFE",
    "AFE_back_left_joint": "BL AFE",
    "HAA_back_right_joint": "BR HAA",
    "HFE_back_right_joint": "BR HFE",
    "KFE_back_right_joint": "BR KFE",
    "AFE_back_right_joint": "BR AFE",
}

# (row label, right joint index, left joint index) — dial MPC order.
FRONT_JOINT_ROWS: Tuple[Tuple[str, int, int], ...] = (
    ("HAA", 3, 0),
    ("HFE", 4, 1),
    ("KFE", 5, 2),
)
BACK_JOINT_ROWS: Tuple[Tuple[str, int, int], ...] = (
    ("HAA", 10, 6),
    ("HFE", 11, 7),
    ("KFE", 12, 8),
    ("AFE", 13, 9),
)
