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
        self._gait_phase = {
            "stand": jnp.zeros(4),
            "walk": jnp.array([0.0, 0.5, 0.75, 0.25]),
            "trot": jnp.array([0.0, 0.5, 0.5, 0.0]),
        }
        self._gait_params = {
            # ratio, cadence, amplitude
            "stand": jnp.array([1.0, 1.0, 0.0]),
            "walk": jnp.array([0.75, 1.0, 0.06]),
            "trot": jnp.array([0.45, 1.5, 0.07]),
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
            [0.25, 0.45, 0.35, 0.25, 0.45, 0.35, 0.35, 0.55, 0.45, 0.35, 0.35, 0.55, 0.45, 0.35]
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
            "pos_tar": jnp.array([0.0, 0.0, 0.80]),
            "vel_tar": jnp.array([0.0, 0.0, 0.0]),
            "ang_vel_tar": jnp.array([0.0, 0.0, 0.0]),
            "yaw_tar": 0.0,
            "step": 0,
            "z_feet": jnp.zeros(4),
            "z_feet_tar": jnp.zeros(4),
            "randomize_target": self._config.randomize_tasks,
            "last_contact": jnp.zeros(4, dtype=jnp.bool_),
            "feet_air_time": jnp.zeros(4),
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

        z_feet = pipeline_state.site_xpos[self._feet_site_id][:, 2]
        duty_ratio, cadence, amplitude = self._gait_params[self._gait]
        phases = self._gait_phase[self._gait]
        z_feet_tar = get_foot_step(
            duty_ratio, cadence, amplitude, phases, state.info["step"] * self.dt
        )
        reward_gaits = -jnp.sum(((z_feet_tar - z_feet) / 0.05) ** 2)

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
            reward_gaits * (0.1 if self._gait == "stand" else 0.15)
            + reward_upright * 0.5
            + reward_yaw * 0.3
            + reward_vel * 1.0
            + reward_ang_vel * 1.0
            + reward_height * 1.0
            + reward_energy * 0.0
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
