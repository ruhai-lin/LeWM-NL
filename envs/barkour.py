"""Barkour MJX environment with a ViNL-style navigation episode wrapper."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from etils import epath
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
import numpy as np

from envs.terrain import TerrainMap
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.barkour import joystick as barkour_joystick


SUCCESS_RADIUS = 0.3235


def configure_menagerie_cache(path: str | Path | None = None) -> epath.Path:
    cache_path = Path(
        path
        or os.environ.get(
            "LEWMNL_MENAGERIE_PATH",
            Path.home() / ".cache" / "lewm-nl" / "mujoco_menagerie",
        )
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    mjx_env.EXTERNAL_DEPS_PATH = epath.Path(cache_path.parent)
    mjx_env.MENAGERIE_PATH = epath.Path(cache_path)
    return mjx_env.MENAGERIE_PATH


def default_config() -> config_dict.ConfigDict:
    config = barkour_joystick.default_config()
    config.lin_vel_x = [0.0, 1.0]
    config.lin_vel_y = [0.0, 0.0]
    config.ang_vel_yaw = [-1.0, 1.0]
    config.episode_length = 750
    config.velocity_kick = [0.0, 0.0]
    config.kick_wait_steps = [10_000, 10_001]
    config.impl = "jax"
    return config


class BarkourNavigation(barkour_joystick.Joystick):
    """Barkour joystick task with static map walls and goal-conditioned commands."""

    def __init__(
        self,
        terrain: TerrainMap,
        config: config_dict.ConfigDict | None = None,
        config_overrides: dict[str, Any] | None = None,
        *,
        add_obstacles: bool = True,
    ):
        self.terrain = terrain
        self._add_obstacles = add_obstacles
        mjx_env.MjxEnv.__init__(self, config or default_config(), config_overrides)

        xml_path = mjx_env.MENAGERIE_PATH / "google_barkour_vb" / "scene_mjx.xml"
        self._xml_path = xml_path.as_posix()
        self._model_assets = barkour_joystick.get_assets()
        mj_spec = mujoco.MjSpec.from_file(
            xml_path.as_posix(), assets=self._model_assets
        )
        self._add_contact_sensors(mj_spec)
        if add_obstacles:
            self._add_map_obstacles(mj_spec)

        mj_model = mj_spec.compile()
        mj_model.vis.global_.offwidth = 3840
        mj_model.vis.global_.offheight = 2160
        mj_model.stat.center[:] = np.array([0.0, 0.0, 0.35])
        mj_model.stat.extent = max(terrain.world_size, 4.0)
        mj_model.dof_damping[6:] = 0.5239
        mj_model.actuator_gainprm[:, 0] = 35.0
        mj_model.actuator_biasprm[:, 1] = -35.0

        self._mj_model = mj_model
        self._mj_model.opt.timestep = self._config.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        self._post_init()
        self._init_q = self._init_q.at[0].set(terrain.episode.start[0])
        self._init_q = self._init_q.at[1].set(terrain.episode.start[1])

    def _add_contact_sensors(self, mj_spec: mujoco.MjSpec) -> None:
        sensor_names = []
        for geom in barkour_joystick._FEET_GEOMS:
            name = f"{geom}_floor_found"
            mj_spec.add_sensor(
                name=name,
                type=mujoco.mjtSensor.mjSENS_CONTACT,
                objtype=mujoco.mjtObj.mjOBJ_GEOM,
                objname=geom,
                reftype=mujoco.mjtObj.mjOBJ_GEOM,
                refname="floor",
                intprm=[1, 1, 1],
                datatype=mujoco.mjtDataType.mjDATATYPE_REAL,
                needstage=mujoco.mjtStage.mjSTAGE_ACC,
                dim=1,
            )
            sensor_names.append(name)
        self._feet_floor_found_sensor = sensor_names

    def _add_map_obstacles(self, mj_spec: mujoco.MjSpec) -> None:
        for idx, obstacle in enumerate(self.terrain.obstacles):
            mj_spec.worldbody.add_geom(
                name=f"map_wall_{idx:04d}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[
                    obstacle.center[0],
                    obstacle.center[1],
                    obstacle.height / 2.0,
                ],
                size=[
                    obstacle.half_size[0],
                    obstacle.half_size[1],
                    obstacle.height / 2.0,
                ],
                rgba=[0.35, 0.35, 0.35, 1.0],
                friction=[1.0, 0.01, 0.001],
                contype=1,
                conaffinity=1,
                condim=3,
            )

    def command_to_goal(self, data: mjx.Data) -> jax.Array:
        return self.command_to_xy(data, self.terrain.episode.goal)

    def command_to_xy(self, data: mjx.Data, target_xy: tuple[float, float]) -> jax.Array:
        xy = data.qpos[:2]
        target = jp.array(target_xy)
        delta = target - xy
        distance = jp.linalg.norm(delta)
        desired_heading = jp.arctan2(delta[1], delta[0])
        forward_heading = _wrap_angle(_yaw_from_quat(data.qpos[3:7]) + jp.pi)
        heading_error = _wrap_angle(desired_heading - forward_heading)
        alignment = jp.clip(jp.cos(heading_error), 0.0, 1.0)
        lin_x = jp.clip(distance * 0.8, 0.0, 1.0) * alignment
        yaw = jp.clip(heading_error * 2.0, -1.0, 1.0)
        lin_x = jp.where(distance < SUCCESS_RADIUS, 0.0, lin_x)
        yaw = jp.where(distance < SUCCESS_RADIUS, 0.0, yaw)
        return jp.array([lin_x, 0.0, yaw])

    def distance_to_goal(self, data: mjx.Data) -> jax.Array:
        return jp.linalg.norm(jp.array(self.terrain.episode.goal) - data.qpos[:2])

    def state_with_command_obs(
        self, state: mjx_env.State, command: jax.Array, rng: jax.Array
    ) -> mjx_env.State:
        info = dict(state.info)
        info["command"] = command
        obs = self._get_obs(state.data, info, state.obs, rng)
        return state.replace(obs=obs, info=info)


def heuristic_trot_action(step: int, command: jax.Array, action_size: int) -> jax.Array:
    """Tiny open-loop gait: useful for smoke tests, not a trained controller."""
    phase = step * 0.32
    forward = float(np.clip(np.asarray(command)[0], 0.0, 1.0))
    yaw = float(np.clip(np.asarray(command)[2], -1.0, 1.0))
    action = np.zeros(action_size, dtype=np.float32)
    leg_phase = [0.0, np.pi, np.pi, 0.0]
    for leg in range(4):
        s = np.sin(phase + leg_phase[leg])
        base = 3 * leg
        action[base] = 0.10 * yaw * (1.0 if leg < 2 else -1.0)
        action[base + 1] = 0.45 * forward * s
        action[base + 2] = -0.35 * forward * s
    return jp.array(action)


def _yaw_from_quat(quat: jax.Array) -> jax.Array:
    w, x, y, z = quat
    return jp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(angle: jax.Array) -> jax.Array:
    return (angle + jp.pi) % (2.0 * jp.pi) - jp.pi
