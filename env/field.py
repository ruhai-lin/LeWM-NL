"""Open obstacle plane for locomotion (video2).

A wall-less flat plane densely scattered with small, low cuboid obstacles that
Barkour must step over while following a velocity command -- the ViNL "locomotion
over obstacles" setting. Obstacle sizing/markers/camera technique mirror the
hand-tuned env/room.py.

Two entry points:
  - obstacle_field_spec(...): a MjSpec with the plane + scattered obstacles, used
    both for rendering (video2) and as the base for the training env.
  - ObstacleField: an MJX locomotion env (subclass of the playground Barkour
    Joystick, which already walks robustly) with the obstacles baked in and a
    height scan + foot-obstacle-collision metric for ViNL-style training.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.barkour import joystick as barkour_joystick


# Command-frame convention (verified against the user's eye-check of the full
# video): a POSITIVE joystick lin_vel_x makes Barkour move BACKWARD (head trails).
# To make the robot walk HEAD-FIRST toward its intended forward direction we
# issue a NEGATIVE lin_vel_x. FORWARD_SIGN is the single source of truth for this
# flip; multiply the intended forward speed by it when building any command.
FORWARD_SIGN = -1.0

# Obstacle sizing mirrors env/room.py's tuned values (small + low), nudged a
# little taller so stepping over them is a genuine gait challenge.
OBSTACLE_HALF_MIN = 0.04
OBSTACLE_HALF_MAX = 0.10
OBSTACLE_HALF_LONG_MAX = 0.20  # long-axis half-size upper bound -> bar-shaped obstacles
OBSTACLE_HEIGHT_MIN = 0.04
OBSTACLE_HEIGHT_MAX = 0.10


@dataclass(frozen=True)
class FieldObstacles:
    centers: np.ndarray   # (N, 2)
    half_sizes: np.ndarray  # (N, 2)
    heights: np.ndarray   # (N,)


def scatter_obstacles(
    *, plane_size: float, density: int, seed: int, clear_radius: float = 0.6
) -> FieldObstacles:
    """Scatter `density` small low cuboids over an plane_size x plane_size area,
    leaving a clear circle of radius `clear_radius` at the origin (spawn)."""
    density = int(round(density * (plane_size / 8.0) ** 2))
    rng = np.random.default_rng(seed)
    half = plane_size / 2.0
    centers, halves, heights = [], [], []
    while len(centers) < density:
        x = float(rng.uniform(-half, half))
        y = float(rng.uniform(-half, half))
        if np.hypot(x, y) < clear_radius:
            continue
        centers.append((x, y))
        long_half = float(rng.uniform(OBSTACLE_HALF_MIN, OBSTACLE_HALF_LONG_MAX))
        short_half = float(rng.uniform(OBSTACLE_HALF_MIN, OBSTACLE_HALF_MAX))
        # 50% chance the long axis is x, otherwise y -> bars in both orientations.
        if rng.random() < 0.5:
            halves.append((long_half, short_half))
        else:
            halves.append((short_half, long_half))
        heights.append(float(rng.uniform(OBSTACLE_HEIGHT_MIN, OBSTACLE_HEIGHT_MAX)))
    return FieldObstacles(np.array(centers), np.array(halves), np.array(heights))


def _add_obstacle_geoms(spec, obstacles: FieldObstacles) -> None:
    for i in range(len(obstacles.centers)):
        cx, cy = obstacles.centers[i]
        hx, hy = obstacles.half_sizes[i]
        hh = obstacles.heights[i] / 2.0
        spec.worldbody.add_geom(
            name=f"obstacle_{i:04d}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[float(cx), float(cy), hh],
            size=[float(hx), float(hy), float(hh)],
            rgba=[0.45, 0.45, 0.48, 1.0],
            friction=[1.0, 0.01, 0.001],
            contype=1, conaffinity=1, condim=3,
        )


def height_grid_from(obstacles: FieldObstacles, plane_size: float, cell: float = 0.05):
    """Rasterize a per-cell max obstacle height grid (the privileged height map)."""
    n = int(round(plane_size / cell))
    grid = np.zeros((n, n), dtype=np.float32)
    half = plane_size / 2.0
    for i in range(len(obstacles.centers)):
        cx, cy = obstacles.centers[i]
        hx, hy = obstacles.half_sizes[i]
        c0 = int(np.clip((cx - hx + half) / cell, 0, n - 1))
        c1 = int(np.clip((cx + hx + half) / cell, 0, n))
        r0 = int(np.clip((half - (cy + hy)) / cell, 0, n - 1))
        r1 = int(np.clip((half - (cy - hy)) / cell, 0, n))
        if c0 < c1 and r0 < r1:
            block = grid[r0:r1, c0:c1]
            np.maximum(block, obstacles.heights[i], out=block)
    return grid, cell


def obstacle_field_spec(
    *, plane_size: float = 16.0, density: int = 200, seed: int = 0
):
    """MjSpec: Barkour scene + scattered obstacles (no walls). For rendering."""
    obstacles = scatter_obstacles(plane_size=plane_size, density=density, seed=seed)
    xml_path = mjx_env.MENAGERIE_PATH / "google_barkour_vb" / "scene_mjx.xml"
    spec = mujoco.MjSpec.from_file(
        xml_path.as_posix(), assets=barkour_joystick.get_assets()
    )
    _add_obstacle_geoms(spec, obstacles)
    return spec, obstacles


# --- ViNL-style locomotion training env --------------------------------------
# 187-point privileged height scan (17 x 11, base frame), foot-obstacle-collision
# metric, command-frame helpers. Reuses logic validated in the previous attempt.

FOOT_COLLISION_FORCE = 1.0  # Newtons; ViNL feet_step threshold
HEIGHT_POINTS_X = jp.arange(-0.8, 0.81, 0.1)  # 17 points
HEIGHT_POINTS_Y = jp.arange(-0.5, 0.51, 0.1)  # 11 points
NUM_HEIGHT_POINTS = 187


def _yaw_from_command_sensor(quat: jax.Array) -> jax.Array:
    w, x, y, z = quat
    return jp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _eight_yaw_quats() -> jax.Array:
    """Eight discrete base-yaw quaternions (0,45,...,315deg about world z) for
    randomized spawn headings. Discrete (not continuous) keeps the command frame
    predictable while covering all directions."""
    yaws = jp.arange(8) * (jp.pi / 4.0)
    half = yaws / 2.0
    return jp.stack(
        [jp.cos(half), jp.zeros(8), jp.zeros(8), jp.sin(half)], axis=-1
    )  # (8, 4) quaternions [w, x, y, z]


class ObstacleField(barkour_joystick.Joystick):
    """Barkour joystick locomotion over a scattered obstacle field.

    Subclasses the playground Joystick (the verified forward-walker, with
    randomized velocity+yaw command sampling -> the teacher learns to turn). Bakes
    the obstacles into the model and exposes a privileged 187-dim height scan and a
    force-based foot-obstacle-collision count for ViNL-style training/metrics.
    """

    def __init__(self, config=None, config_overrides=None, *, plane_size=16.0,
                 density=200, obstacle_seed=0, foot_collision_penalty=0.0,
                 randomize_spawn=False):
        self._obstacles = scatter_obstacles(
            plane_size=plane_size, density=density, seed=obstacle_seed
        )
        grid, cell = height_grid_from(self._obstacles, plane_size)
        self._cell = cell
        self._foot_collision_penalty = foot_collision_penalty
        self._randomize_spawn = randomize_spawn
        mjx_env.MjxEnv.__init__(self, config or barkour_joystick.default_config(), config_overrides)

        xml_path = mjx_env.MENAGERIE_PATH / "google_barkour_vb" / "scene_mjx.xml"
        spec = mujoco.MjSpec.from_file(xml_path.as_posix(), assets=barkour_joystick.get_assets())
        self._add_floor_contact_sensors(spec)
        _add_obstacle_geoms(spec, self._obstacles)
        mj_model = spec.compile()
        mj_model.opt.timestep = self._config.sim_dt
        self._mj_model = mj_model
        self._mjx_model = mjx.put_model(mj_model, impl=self._config.impl)
        self._floor_geom_id = mj_model.geom("floor").id
        self._foot_geom_ids = jp.array(
            [mj_model.geom(n).id for n in barkour_joystick._FEET_GEOMS], dtype=jp.int32
        )
        self._height_grid = jp.array(grid)
        px, py = jp.meshgrid(HEIGHT_POINTS_X, HEIGHT_POINTS_Y, indexing="xy")
        self._height_points = jp.stack([px.reshape(-1), py.reshape(-1)], axis=-1)
        self._spawn_xy = self._free_spawn_cells(grid, cell, plane_size)
        self._spawn_quats = _eight_yaw_quats()
        self._post_init()

    def _free_spawn_cells(self, grid, cell, plane_size, edge_margin=2.0,
                          max_candidates=50000):
        """Precompute free (obstacle-free) spawn XY for randomized starts, kept a
        margin in from the field edge so the robot stays immersed in clutter.
        Returns a (K,2) jax array; reset() samples a random row."""
        free_rows, free_cols = np.where(np.asarray(grid) == 0.0)
        # cell (row,col) -> world xy (origin at field center, +y up = decreasing row)
        x = (free_cols + 0.5) * cell - plane_size / 2.0
        y = plane_size / 2.0 - (free_rows + 0.5) * cell
        keep = (np.abs(x) <= plane_size / 2.0 - edge_margin) & (
            np.abs(y) <= plane_size / 2.0 - edge_margin
        )
        xy = np.stack([x[keep], y[keep]], axis=-1).astype(np.float32)
        if len(xy) > max_candidates:  # subsample to keep the array light
            sel = np.random.default_rng(0).choice(len(xy), max_candidates, replace=False)
            xy = xy[sel]
        return jp.array(xy)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        """Base Joystick.reset, but when randomize_spawn the base XY is a random
        free cell and the base yaw one of 8 discrete headings, so the teacher
        learns to traverse clutter from anywhere (not just the origin circle).
        Everything else is identical to the base reset."""
        if not self._randomize_spawn:
            return super().reset(rng)

        rng, cmd_rng, noise_rng = jax.random.split(rng, 3)
        rng, xy_rng, yaw_rng = jax.random.split(rng, 3)
        qpos = self._init_q
        spawn_xy = self._spawn_xy[jax.random.randint(xy_rng, (), 0, self._spawn_xy.shape[0])]
        spawn_quat = self._spawn_quats[jax.random.randint(yaw_rng, (), 0, 8)]
        qpos = qpos.at[:2].set(spawn_xy).at[3:7].set(spawn_quat)

        data = mjx_env.make_data(
            self.mj_model,
            qpos=qpos,
            qvel=jp.zeros(self.mjx_model.nv),
            impl=self.mjx_model.impl.value,
            naconmax=self._config.naconmax,
            njmax=self._config.njmax,
        )
        data = mjx.forward(self.mjx_model, data)

        rng, key1, key2, key3 = jax.random.split(rng, 4)
        kick_wait_steps = jax.random.randint(
            key1, (1,), minval=self._config.kick_wait_steps[0],
            maxval=self._config.kick_wait_steps[1])
        kick_duration_steps = jax.random.randint(
            key2, (1,), minval=self._config.kick_duration_steps[0],
            maxval=self._config.kick_duration_steps[1])
        vel_kick = jax.random.uniform(
            key3, minval=self._config.velocity_kick[0],
            maxval=self._config.velocity_kick[1])

        info = {
            "rng": rng,
            "last_act": jp.zeros(self.mjx_model.nu),
            "last_vel": jp.zeros(self.mjx_model.nv - 6),
            "command": self.sample_command(cmd_rng),
            "last_contact": jp.zeros(len(barkour_joystick._FEET_SITES), dtype=bool),
            "feet_air_time": jp.zeros(len(barkour_joystick._FEET_SITES)),
            "kick_wait_steps": kick_wait_steps,
            "kick_duration_steps": kick_duration_steps,
            "vel_kick": vel_kick,
            "kick_dir": jp.zeros(3, dtype=float),
            "last_kick_step": jp.array([-jp.inf], dtype=float),
            "step": 0,
        }
        metrics = {k: jp.zeros(()) for k in
                   (f"reward/{s}" for s in self._config.reward_config.scales.keys())}
        obs_history = jp.zeros(15 * 31)
        obs = self._get_obs(data, info, obs_history, noise_rng)
        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def _add_floor_contact_sensors(self, spec) -> None:
        # The Joystick base reads per-foot floor-contact sensors by name (it
        # normally sets this in its own __init__, which we bypass). Add them and
        # store the name list the base step() expects.
        names = []
        for geom in barkour_joystick._FEET_GEOMS:
            name = f"{geom}_floor_found"
            spec.add_sensor(
                name=name,
                type=mujoco.mjtSensor.mjSENS_CONTACT,
                objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=geom,
                reftype=mujoco.mjtObj.mjOBJ_GEOM, refname="floor",
                intprm=[1, 1, 1],
                datatype=mujoco.mjtDataType.mjDATATYPE_REAL,
                needstage=mujoco.mjtStage.mjSTAGE_ACC, dim=1,
            )
            names.append(name)
        self._feet_floor_found_sensor = names

    def _get_obs(self, data, info, obs_history, rng):
        """Privileged ViNL teacher observation: the base 465-dim proprioception
        history (15x31) with the 187-dim privileged height scan appended -> 652.
        `obs_history` is the full previous obs; its first 465 entries are the
        proprio history the base env rolls, the last 187 are the (stateless)
        height scan we recompute each step."""
        proprio = super()._get_obs(data, info, obs_history[: 15 * 31], rng)
        return jp.concatenate([proprio, self.height_scan(data)])

    def command_frame_yaw(self, data: mjx.Data) -> jax.Array:
        return _yaw_from_command_sensor(self._get_sensor_data(data, "orientation"))

    def height_scan(self, data: mjx.Data) -> jax.Array:
        yaw = self.command_frame_yaw(data)
        cos_y, sin_y = jp.cos(yaw), jp.sin(yaw)
        px, py = self._height_points[:, 0], self._height_points[:, 1]
        wx = data.qpos[0] + cos_y * px - sin_y * py
        wy = data.qpos[1] + sin_y * px + cos_y * py
        return jp.clip(data.qpos[2] - 0.5 - self._sample_height(wx, wy), -1.0, 1.0)

    def _sample_height(self, x, y) -> jax.Array:
        n = self._height_grid.shape[0]
        col = jp.clip(jp.floor((x + n * self._cell / 2.0) / self._cell), 0, n - 1).astype(jp.int32)
        row = jp.clip(jp.floor((n * self._cell / 2.0 - y) / self._cell), 0, n - 1).astype(jp.int32)
        return self._height_grid[row, col]

    def foot_obstacle_collisions(self, data: mjx.Data) -> jax.Array:
        contact = data._impl.contact
        nf = jp.where(contact.efc_address >= 0,
                      jp.abs(data._impl.efc_force[contact.efc_address]), 0.0)
        is_foot = jp.isin(contact.geom1, self._foot_geom_ids) | jp.isin(contact.geom2, self._foot_geom_ids)
        is_floor = (contact.geom1 == self._floor_geom_id) | (contact.geom2 == self._floor_geom_id)
        return jp.sum(is_foot & ~is_floor & (nf > FOOT_COLLISION_FORCE)).astype(jp.int32)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        next_state = super().step(state, action)
        if self._foot_collision_penalty > 0.0:
            # Penalize feet HITTING obstacles so the policy learns to step over.
            # Bounded (per-step, "any foot collided") and clipped to >=0 so it can
            # not dominate the velocity-tracking reward (the failure mode that
            # froze earlier teachers when the penalty was ~50x too large).
            hit = (self.foot_obstacle_collisions(next_state.data) > 0).astype(jp.float32)
            reward = jp.maximum(next_state.reward - self._foot_collision_penalty * hit, 0.0)
            next_state = next_state.replace(reward=reward)
        return next_state
