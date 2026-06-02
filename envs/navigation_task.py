"""Hierarchical ViNL-style navigation task for Barkour."""

from __future__ import annotations

from collections.abc import Callable
import math

import jax
import jax.numpy as jp
from ml_collections import config_dict

from envs.barkour import BarkourNavigation
from envs.barkour import SUCCESS_RADIUS
from envs.barkour import _wrap_angle
from envs.barkour import _yaw_from_quat
from envs.terrain import TerrainMap
from mujoco_playground._src import mjx_env


LowPolicy = Callable[[jax.Array, jax.Array], tuple[jax.Array, object]]


def default_nav_config() -> config_dict.ConfigDict:
    config = config_dict.ConfigDict()
    config.nav_interval = 25
    config.max_lin_vel = 1.0
    config.max_yaw_vel = 1.0
    config.ray_count = 32
    config.ray_fov = math.pi
    config.ray_range = 5.0
    config.ray_step = 0.12
    config.progress_reward = 8.0
    config.success_reward = 50.0
    config.done_penalty = 10.0
    config.time_penalty = 0.05
    config.stall_penalty = 0.2
    config.action_penalty = 0.01
    return config


class BarkourNavPolicyTask(BarkourNavigation):
    """High-level command policy wrapped around a frozen Barkour controller."""

    def __init__(
        self,
        terrain: TerrainMap,
        low_policy: LowPolicy,
        config: config_dict.ConfigDict | None = None,
        config_overrides: dict | None = None,
        *,
        nav_config: config_dict.ConfigDict | None = None,
        add_obstacles: bool = True,
    ):
        super().__init__(
            terrain,
            config=config,
            config_overrides=config_overrides,
            add_obstacles=add_obstacles,
        )
        self.low_policy = low_policy
        self.nav_config = (nav_config or default_nav_config()).lock()
        self._occupancy = jp.array(terrain.occupancy)
        self._ray_angles = jp.linspace(
            -self.nav_config.ray_fov / 2.0,
            self.nav_config.ray_fov / 2.0,
            self.nav_config.ray_count,
        )
        self._ray_ranges = jp.arange(
            self.nav_config.ray_step,
            self.nav_config.ray_range + self.nav_config.ray_step,
            self.nav_config.ray_step,
        )

    @property
    def action_size(self) -> int:
        return 2

    def reset(self, rng: jax.Array) -> mjx_env.State:
        state = super().reset(rng)
        distance, heading_error = self._rho_theta(state.data)
        info = dict(state.info)
        info["low_obs"] = state.obs
        info["nav_prev_distance"] = distance
        info["nav_step"] = jp.array(0, dtype=jp.int32)
        metrics = dict(state.metrics)
        metrics["nav/success"] = jp.array(0.0)
        metrics["nav/distance"] = distance
        metrics["nav/progress"] = jp.array(0.0)
        metrics["nav/dist_traveled"] = jp.array(0.0)
        obs = self._nav_obs(state.data, distance, heading_error)
        return state.replace(obs=obs, metrics=metrics, info=info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        rng = state.info["rng"]
        command = self._action_to_command(action)
        initial_distance = state.info["nav_prev_distance"]
        initial_xy = state.data.qpos[:2]

        def body(carry, _):
            low_state, rng = carry
            rng, obs_rng, act_rng = jax.random.split(rng, 3)
            low_state = low_state.replace(obs=low_state.info["low_obs"])
            low_state = self.state_with_command_obs(low_state, command, obs_rng)
            low_action, _ = self.low_policy(low_state.obs, act_rng)
            next_state = super(BarkourNavPolicyTask, self).step(low_state, low_action)
            info = dict(next_state.info)
            info["low_obs"] = next_state.obs
            distance, heading_error = self._rho_theta(next_state.data)
            high_obs = self._nav_obs(next_state.data, distance, heading_error)
            next_state = next_state.replace(obs=high_obs, info=info)
            success = distance <= SUCCESS_RADIUS
            low_done = next_state.done > 0.0
            return (next_state, rng), {
                "distance": distance,
                "success": success,
                "low_done": low_done,
            }

        (state, rng), transitions = jax.lax.scan(
            body, (state, rng), None, self.nav_config.nav_interval
        )
        final_distance, heading_error = self._rho_theta(state.data)
        success = jp.any(transitions["success"])
        low_done = jp.any(transitions["low_done"])
        progress = initial_distance - final_distance
        xy = state.data.qpos[:2]
        dist_delta = jp.linalg.norm(xy - initial_xy)
        reward = (
            self.nav_config.progress_reward * progress
            + self.nav_config.success_reward * success
            - self.nav_config.done_penalty * (low_done & ~success)
            - self.nav_config.time_penalty
            - self.nav_config.stall_penalty * (dist_delta < 0.01)
            - self.nav_config.action_penalty * jp.sum(jp.square(action))
        )
        done = (success | low_done).astype(jp.float32)
        info = dict(state.info)
        info["rng"] = rng
        info["nav_prev_distance"] = final_distance
        info["nav_step"] = info["nav_step"] + 1
        obs = self._nav_obs(state.data, final_distance, heading_error)
        metrics = dict(state.metrics)
        metrics["nav/success"] = success.astype(jp.float32)
        metrics["nav/distance"] = final_distance
        metrics["nav/progress"] = progress
        metrics["nav/dist_traveled"] = dist_delta
        return state.replace(obs=obs, reward=reward, done=done, metrics=metrics, info=info)

    def _action_to_command(self, action: jax.Array) -> jax.Array:
        clipped = jp.clip(action, -1.0, 1.0)
        lin_vel = (clipped[0] + 1.0) * 0.5 * self.nav_config.max_lin_vel
        yaw_vel = clipped[1] * self.nav_config.max_yaw_vel
        return jp.array([lin_vel, 0.0, yaw_vel])

    def _nav_obs(
        self, data, distance: jax.Array, heading_error: jax.Array
    ) -> jax.Array:
        rays = self._ray_depths(data)
        return jp.concatenate(
            [
                jp.array([
                    distance / self.terrain.world_size,
                    jp.sin(heading_error),
                    jp.cos(heading_error),
                ]),
                rays / self.nav_config.ray_range,
            ]
        )

    def _rho_theta(self, data) -> tuple[jax.Array, jax.Array]:
        xy = data.qpos[:2]
        delta = jp.array(self.terrain.episode.goal) - xy
        distance = jp.linalg.norm(delta)
        desired_heading = jp.arctan2(delta[1], delta[0])
        forward_heading = _wrap_angle(_yaw_from_quat(data.qpos[3:7]) + jp.pi)
        heading_error = _wrap_angle(desired_heading - forward_heading)
        return distance, heading_error

    def _ray_depths(self, data) -> jax.Array:
        xy = data.qpos[:2]
        forward_heading = _wrap_angle(_yaw_from_quat(data.qpos[3:7]) + jp.pi)
        angles = forward_heading + self._ray_angles
        points = xy + self._ray_ranges[:, None, None] * jp.stack(
            [jp.cos(angles), jp.sin(angles)], axis=-1
        )[None, :, :]
        hits = self._occupied(points)
        any_hit = jp.any(hits, axis=0)
        hit_idx = jp.argmax(hits, axis=0)
        hit_distance = self._ray_ranges[hit_idx]
        return jp.where(any_hit, hit_distance, self.nav_config.ray_range)

    def _occupied(self, xy: jax.Array) -> jax.Array:
        n_rows, n_cols = self._occupancy.shape
        col = jp.floor(xy[..., 0] / self.terrain.cell_size + n_cols / 2.0).astype(
            jp.int32
        )
        row = jp.floor(n_rows / 2.0 - xy[..., 1] / self.terrain.cell_size).astype(
            jp.int32
        )
        in_bounds = (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols)
        row = jp.clip(row, 0, n_rows - 1)
        col = jp.clip(col, 0, n_cols - 1)
        return (~in_bounds) | self._occupancy[row, col]
