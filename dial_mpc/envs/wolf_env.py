from dataclasses import dataclass, field
from functools import partial
from typing import Any, Sequence, Union

import numpy as np

import jax
import jax.numpy as jnp

from brax import math
import brax.base as base
from brax.base import System
from brax import envs as brax_envs
from brax.envs.base import State
from brax.io import mjcf

import mujoco

from dial_mpc.envs.base_env import BaseEnv, BaseEnvConfig
from dial_mpc.utils.function_utils import global_to_body_velocity, get_foot_step
from dial_mpc.utils.io_utils import get_model_path

# Gait scaling vs Unitree Go2 (mjx_go2_force.xml / unitree_go2_env trot).
#
# Body (HFE front-back x-span, URDF FK at zero joint angles):
#   Go2 hip bodies x=±0.1934 m -> 0.3868 m
#   Wolf HFE_front_* x≈0.4125, HFE_back_* x≈-0.3915 -> 0.8040 m
#
# Leg (sum of |joint origin| along HFE->foot chain; avoids bent home pose):
#   Go2 MJCF thigh+calf offsets -> 0.426 m
#   Wolf URDF FL (KFE+foot) 0.739 m, BL (KFE+AFE+foot) 0.818 m -> mean 0.779 m
_GO2_HFE_SPAN = 0.3868
_WOLF_HFE_SPAN = 0.8040
_GO2_LEG_LEN = 0.4260
_WOLF_LEG_LEN_FRONT = 0.7390
_WOLF_LEG_LEN_BACK = 0.8182
_WOLF_LEG_LEN = 0.7786  # mean; kept for walk / legacy trot
_CADENCE_SCALE = _GO2_HFE_SPAN / _WOLF_HFE_SPAN
_LEG_SCALE = _WOLF_LEG_LEN / _GO2_LEG_LEN
_LEG_SCALE_FRONT = _WOLF_LEG_LEN_FRONT / _GO2_LEG_LEN
_LEG_SCALE_BACK = _WOLF_LEG_LEN_BACK / _GO2_LEG_LEN
# Go2 trot @ 0.8 m/s uses cadence 2.0 Hz -> stride 0.4 m/cycle; scale by body length.
_STRIDE_NOMINAL = (0.8 / 2.0) * (_WOLF_HFE_SPAN / _GO2_HFE_SPAN)


def _wolf_trot_params(vx: float) -> jnp.ndarray:
    """Scale Go2-style trot to Wolf geometry: lower cadence, higher duty & amplitude."""
    duty = 0.504 - 0.015 * max(0.0, vx - 0.8)
    cadence = vx / _STRIDE_NOMINAL
    amplitude = 0.08 * _LEG_SCALE + 0.002 * max(0.0, vx - 0.8)
    return jnp.array([duty, cadence, amplitude])


def _wolf_trot_per_leg_amps(vx: float) -> jnp.ndarray:
    """Per-foot swing height: front legs are 3-DOF with weaker +act lift near home pose."""
    base = 0.08 + 0.002 * max(0.0, vx - 0.8)
    front = base * _LEG_SCALE_FRONT * 0.82
    back = base * _LEG_SCALE_BACK * 0.95
    return jnp.array([front, front, back, back])


def _wolf_trot_v20_params() -> jnp.ndarray:
    # Tuned for 2 m/s: slower cadence + longer stance; front amp reduced vs back.
    return jnp.array([0.50, 1.4, 0.0])


def _wolf_trot_v20_amps() -> jnp.ndarray:
    return jnp.array([0.10, 0.10, 0.14, 0.14])


def _wolf_trot_v30_params() -> jnp.ndarray:
    # Tuned for 3 m/s: cadence scaled from validated v20 (1.4 Hz @ 2 m/s), not _wolf_trot_params.
    return jnp.array([0.40, 2.1, 0.0])


def _wolf_trot_v30_amps() -> jnp.ndarray:
    return jnp.array([0.11, 0.11, 0.15, 0.15])


def _wolf_trot_v40_params() -> jnp.ndarray:
    # Tuned for 4 m/s: cadence from v20 scale (1.4 Hz @ 2 m/s → 2.8 Hz).
    return jnp.array([0.38, 2.8, 0.0])


def _wolf_trot_v40_amps() -> jnp.ndarray:
    return jnp.array([0.12, 0.12, 0.16, 0.16])


def _wolf_trot_v50_params() -> jnp.ndarray:
    # Tuned for 5 m/s: cadence from v20 scale (1.4 Hz @ 2 m/s → 3.5 Hz).
    return jnp.array([0.35, 3.5, 0.0])


def _wolf_trot_v50_amps() -> jnp.ndarray:
    return jnp.array([0.13, 0.13, 0.17, 0.17])


def _wolf_walk_params() -> jnp.ndarray:
    go2_walk = (0.75, 1.0, 0.08)
    duty = go2_walk[0] + 0.03 * (_WOLF_HFE_SPAN / _GO2_HFE_SPAN - 1.0)
    cadence = go2_walk[1] * _CADENCE_SCALE
    amplitude = go2_walk[2] * _LEG_SCALE
    return jnp.array([duty, cadence, amplitude])


@dataclass
class WolfEnvConfig(BaseEnvConfig):
    backend: str = "mjx"
    model_scene: str = "mjx_scene_force.xml"
    kp: Union[float, jax.Array] = field(
        default_factory=lambda: jnp.array(
            [
                100.0, 100.0, 100.0,  # front left
                100.0, 100.0, 100.0,  # front right
                100.0, 100.0, 100.0, 100.0,  # back left
                100.0, 100.0, 100.0, 100.0,  # back right
            ]
        )
    )
    kd: Union[float, jax.Array] = field(
        default_factory=lambda: jnp.array(
            [
                1.0, 1.0, 1.0,
                1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0,
            ]
        )
    )
    default_vx: float = 0.0
    default_vy: float = 0.0
    default_vyaw: float = 0.0
    ramp_up_time: float = 1.0
    gait: str = "stand"


class WolfEnv(BaseEnv):
    def __init__(self, config: WolfEnvConfig):
        super().__init__(config)
        self._config = config
        self._foot_radius = 0.022
        self._gait = config.gait
        _trot_phase = jnp.array([0.0, 0.5, 0.5, 0.0])
        self._gait_phase = {
            "stand": jnp.zeros(4),
            "walk": jnp.array([0.0, 0.5, 0.75, 0.25]),
            "trot": _trot_phase,
            "trot_v08": _trot_phase,
            "trot_v20": _trot_phase,
            "trot_v30": _trot_phase,
            "trot_v40": _trot_phase,
            "trot_v50": _trot_phase,
            "trot_v60": _trot_phase,
            "trot_v70": _trot_phase,
        }
        self._gait_params = {
            # duty_ratio, cadence (Hz), amplitude scalar fallback (m)
            "stand": jnp.array([1.0, 1.0, 0.0]),
            "walk": _wolf_walk_params(),
            "trot": _wolf_trot_params(2.0),
            "trot_v08": _wolf_trot_params(0.8),
            "trot_v20": _wolf_trot_v20_params(),
            "trot_v30": _wolf_trot_v30_params(),
            "trot_v40": _wolf_trot_v40_params(),
            "trot_v50": _wolf_trot_v50_params(),
            "trot_v60": _wolf_trot_params(6.0),
            "trot_v70": _wolf_trot_params(7.0),
        }
        self._gait_amps = {
            "trot_v20": _wolf_trot_v20_amps(),
            "trot_v30": _wolf_trot_v30_amps(),
            "trot_v40": _wolf_trot_v40_amps(),
            "trot_v50": _wolf_trot_v50_amps(),
        }
        self._gait_leg_weights = {
            # FL, FR, BL, BR — front 3-DOF legs need stronger gait tracking
            "trot_v20": jnp.array([2.0, 2.0, 1.0, 1.0]),
            "trot_v30": jnp.array([2.0, 2.0, 1.0, 1.0]),
            "trot_v40": jnp.array([2.0, 2.0, 1.0, 1.0]),
            "trot_v50": jnp.array([2.0, 2.0, 1.0, 1.0]),
        }
        if self._gait not in self._gait_params:
            raise ValueError(f"Unsupported gait '{self._gait}'")

        self._torso_idx = mujoco.mj_name2id(
            self.sys.mj_model, mujoco.mjtObj.mjOBJ_BODY.value, "base_link"
        )
        try:
            home_q = self.sys.mj_model.keyframe("home").qpos
        except KeyError:
            home_q = self.sys.init_q
        self._init_q = jnp.array(home_q)
        self._default_pose = jnp.array(home_q[7:])

        self.joint_range = jnp.array(
            [
                [-0.43633, 0.5236],   # HAA FL
                [-3.14, 1.2217],      # HFE FL
                [-1.25, 0.8],         # KFE FL
                [-0.43633, 0.5236],   # HAA FR
                [-3.14, 1.2217],      # HFE FR
                [-1.25, 0.8],         # KFE FR
                [-0.7854, 0.7854],    # HAA BL
                [-1.2, 1.9],          # HFE BL
                [-0.9158, 1.1305],    # KFE BL
                [-1.095, 1.0618],     # AFE BL
                [-0.7854, 0.7854],    # HAA BR
                [-1.2, 1.9],          # HFE BR
                [-0.9158, 1.1305],    # KFE BR
                [-1.095, 1.0618],     # AFE BR
            ]
        )
        self._action_delta = jnp.array(
            # Front HFE/KFE boosted: home pose lifts feet mainly via negative act.
            [0.30, 0.70, 0.55, 0.30, 0.70, 0.55, 0.35, 0.55, 0.45, 0.35, 0.35, 0.55, 0.45, 0.35]
        )

        feet_site = ["FL_foot", "FR_foot", "BL_foot", "BR_foot"]
        feet_site_id = [
            mujoco.mj_name2id(self.sys.mj_model, mujoco.mjtObj.mjOBJ_SITE.value, name)
            for name in feet_site
        ]
        assert not any(site_id == -1 for site_id in feet_site_id), "Foot site not found."
        self._feet_site_id = jnp.array(feet_site_id)

    @partial(jax.jit, static_argnums=(0,))
    def act2joint(self, act: jax.Array) -> jax.Array:
        # Keep MPPI around standing pose; mapping full joint ranges causes violent
        # transients on Wolf's asymmetric 14-DOF layout.
        joint_targets = self._default_pose + act * self._action_delta
        return jnp.clip(joint_targets, self.joint_range[:, 0], self.joint_range[:, 1])

    @partial(jax.jit, static_argnums=(0,))
    def act2tau(self, act: jax.Array, pipeline_state) -> jax.Array:
        joint_target = self.act2joint(act)
        q_all = getattr(pipeline_state, "qpos", getattr(pipeline_state, "q", self._init_q))
        qd_all = getattr(pipeline_state, "qvel", getattr(pipeline_state, "qd", jnp.zeros(6 + len(self.joint_range))))
        q = q_all[7:]
        qd = qd_all[6:]
        q = q[: len(joint_target)]
        qd = qd[: len(joint_target)]
        tau = self._config.kp * (joint_target - q) - self._config.kd * qd
        return jnp.clip(tau, self.joint_torque_range[:, 0], self.joint_torque_range[:, 1])

    def make_system(self, config: WolfEnvConfig) -> System:
        model_path = get_model_path("wolf", config.model_scene)
        sys = mjcf.load(model_path)
        return sys.tree_replace({"opt.timestep": config.timestep})

    def reset(self, rng: jax.Array) -> State:
        rng, _ = jax.random.split(rng)
        pipeline_state = self.pipeline_init(self._init_q, jnp.zeros(self._nv))
        state_info = {
            "rng": rng,
            "pos_tar": jnp.array([0.0, 0.0, 0.60]),
            "vel_tar": jnp.array([0.0, 0.0, 0.0]),
            "ang_vel_tar": jnp.array([0.0, 0.0, 0.0]),
            "yaw_tar": 0.0,
            "step": 0,
            "z_feet": jnp.zeros(4),
            "z_feet_tar": jnp.zeros(4),
            "randomize_target": self._config.randomize_tasks,
            "last_contact": jnp.zeros(4, dtype=jnp.bool_),
            "feet_air_time": jnp.zeros(4),
            "foot_contact": jnp.zeros(4, dtype=jnp.bool_),
            "vel_body": jnp.zeros(3),
        }
        obs = self._get_obs(pipeline_state, state_info)
        reward, done = jnp.zeros(2)
        return State(pipeline_state, obs, reward, done, {}, state_info)

    def step(self, state: State, action: jax.Array) -> State:
        rng, cmd_rng = jax.random.split(state.info["rng"], 2)
        if self._config.leg_control == "position":
            ctrl = self.act2joint(action)
        elif self._config.leg_control == "torque":
            ctrl = self.act2tau(action, state.pipeline_state)
        else:
            raise ValueError(f"Unsupported leg_control: {self._config.leg_control}")

        pipeline_state = self.pipeline_step(state.pipeline_state, ctrl)
        x, xd = pipeline_state.x, pipeline_state.xd
        obs = self._get_obs(pipeline_state, state.info)

        def dont_randomize():
            return (
                jnp.array([self._config.default_vx, self._config.default_vy, 0.0]),
                jnp.array([0.0, 0.0, self._config.default_vyaw]),
            )

        def randomize():
            return self.sample_command(cmd_rng)

        vel_tar, ang_vel_tar = jax.lax.cond(
            (state.info["randomize_target"]) & (state.info["step"] % 500 == 0),
            randomize,
            dont_randomize,
        )
        state.info["vel_tar"] = jnp.minimum(
            vel_tar * state.info["step"] * self.dt / self._config.ramp_up_time, vel_tar
        )
        state.info["ang_vel_tar"] = jnp.minimum(
            ang_vel_tar * state.info["step"] * self.dt / self._config.ramp_up_time,
            ang_vel_tar,
        )

        foot_pos = pipeline_state.site_xpos[self._feet_site_id]
        foot_contact_z = foot_pos[:, 2] - self._foot_radius
        foot_contact = foot_contact_z < 1e-3

        z_feet = foot_pos[:, 2]
        duty_ratio, cadence, amplitude_scalar = self._gait_params[self._gait]
        phases = self._gait_phase[self._gait]
        amplitude = self._gait_amps.get(
            self._gait,
            jnp.full(4, amplitude_scalar),
        )
        z_feet_tar = get_foot_step(
            duty_ratio, cadence, amplitude, phases, state.info["step"] * self.dt
        )
        leg_weights = self._gait_leg_weights.get(self._gait, jnp.ones(4))
        reward_gaits = -jnp.sum(
            leg_weights * ((z_feet_tar - z_feet) / 0.05) ** 2
        )

        pos = x.pos[self._torso_idx - 1]
        up = jnp.array([0.0, 0.0, 1.0])
        vec = math.rotate(up, x.rot[self._torso_idx - 1])
        reward_upright = -jnp.sum(jnp.square(vec - up))

        yaw_tar = (
            state.info["yaw_tar"]
            + state.info["ang_vel_tar"][2] * self.dt * state.info["step"]
        )
        yaw = math.quat_to_euler(x.rot[self._torso_idx - 1])[2]
        d_yaw = yaw - yaw_tar
        reward_yaw = -jnp.square(jnp.atan2(jnp.sin(d_yaw), jnp.cos(d_yaw)))

        vb = global_to_body_velocity(xd.vel[self._torso_idx - 1], x.rot[self._torso_idx - 1])
        ab = global_to_body_velocity(
            xd.ang[self._torso_idx - 1] * jnp.pi / 180.0, x.rot[self._torso_idx - 1]
        )
        reward_vel = -jnp.sum((vb[:2] - state.info["vel_tar"][:2]) ** 2)
        reward_ang_vel = -jnp.sum((ab[2] - state.info["ang_vel_tar"][2]) ** 2)
        reward_height = -jnp.square(pos[2] - state.info["pos_tar"][2])
        qvel_all = getattr(pipeline_state, "qvel", getattr(pipeline_state, "qd", jnp.zeros(6 + len(self.joint_range))))
        reward_energy = -jnp.sum(jnp.maximum(ctrl * qvel_all[6:] / 300.0, 0.0) ** 2)

        reward = (
            # reward_gaits * (0.1 if self._gait == "stand" else 0.15)
            reward_upright * 0.8
            + reward_yaw * 0.3
            + reward_vel * 1.2
            + reward_ang_vel * 1.0
            + reward_height * 1.0
            + reward_energy * 0.001
        )

        joint_angles = getattr(pipeline_state, "q", getattr(pipeline_state, "qpos", self._init_q))[7:]
        done = jnp.dot(vec, up) < 0.0
        done |= jnp.any(joint_angles < self.joint_range[:, 0])
        done |= jnp.any(joint_angles > self.joint_range[:, 1])
        done |= pos[2] < 0.35
        done = done.astype(jnp.float32)

        state.info["step"] += 1
        state.info["rng"] = rng
        state.info["z_feet"] = z_feet
        state.info["z_feet_tar"] = z_feet_tar
        state.info["foot_contact"] = foot_contact
        state.info["last_contact"] = foot_contact
        state.info["vel_body"] = vb

        return state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward, done=done)

    def _get_obs(self, pipeline_state: base.State, state_info: dict[str, Any]) -> jax.Array:
        x, xd = pipeline_state.x, pipeline_state.xd
        vb = global_to_body_velocity(xd.vel[self._torso_idx - 1], x.rot[self._torso_idx - 1])
        ab = global_to_body_velocity(
            xd.ang[self._torso_idx - 1] * jnp.pi / 180.0, x.rot[self._torso_idx - 1]
        )
        return jnp.concatenate(
            [
                state_info["vel_tar"],
                state_info["ang_vel_tar"],
                getattr(pipeline_state, "ctrl", jnp.zeros(len(self.joint_range))),
                getattr(pipeline_state, "qpos", getattr(pipeline_state, "q", self._init_q)),
                vb,
                ab,
                getattr(pipeline_state, "qvel", getattr(pipeline_state, "qd", jnp.zeros(6 + len(self.joint_range))))[6:],
            ]
        )

    def render(
        self,
        trajectory: list[base.State],
        camera: str | None = None,
        width: int = 240,
        height: int = 320,
    ) -> Sequence[np.ndarray]:
        camera = camera or "track"
        return super().render(trajectory, camera=camera, width=width, height=height)

    def sample_command(self, rng: jax.Array) -> tuple[jax.Array, jax.Array]:
        _, key1, key2, key3 = jax.random.split(rng, 4)
        lin_vel_x = jax.random.uniform(key1, (1,), minval=-0.7, maxval=0.7)
        lin_vel_y = jax.random.uniform(key2, (1,), minval=-0.4, maxval=0.4)
        ang_vel_yaw = jax.random.uniform(key3, (1,), minval=-1.0, maxval=1.0)
        return jnp.array([lin_vel_x[0], lin_vel_y[0], 0.0]), jnp.array([0.0, 0.0, ang_vel_yaw[0]])


brax_envs.register_environment("wolf_walk", WolfEnv)
