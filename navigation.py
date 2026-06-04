"""ViNL-style indoor navigation for Barkour (video1 + nav metrics).

A privileged A* high-level planner drives a frozen low-level Barkour walker to a
goal coordinate inside a room loaded from a ViNL PNG map. The high level is ALWAYS
A* on the occupancy grid (this is the `--navigator astar` privileged baseline, not
ViNL's learned Habitat kinNav -- do not report it as kinNav). The swappable axis is
the low-level walker, selected with `--locomotion`:

  --locomotion vinl    : the ViNL-stack low-level walker (a 652-dim Barkour teacher
                         checkpoint: 465 proprio history + 187 privileged height scan).
  --locomotion lewmnl  : reserved for the LeWM low-level walker (not trained yet -> errors).

Every nav step, A* yields a lookahead waypoint; `command_to_xy` turns it into a
[lin_x, 0, yaw] velocity command (handling the Barkour command-frame pi-offset via the
orientation sensor); the frozen walker executes it. We report the ViNL nav metrics
(success, SPL, dist_traveled, feet_collisions, feet_collisions_per_meter, num_steps)
and render a 2x2 fixed-camera video.

Usage:
  .venv/bin/python navigation.py --locomotion vinl --map references/ViNL/resources/maps/map1.png
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
import numpy as np

from etils import epath
from brax.training import checkpoint as brax_checkpoint
from brax.training import networks as brax_networks
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.barkour import joystick as barkour_joystick

_cache = Path.home() / ".cache" / "lewm-nl" / "mujoco_menagerie"
_cache.parent.mkdir(parents=True, exist_ok=True)
mjx_env.EXTERNAL_DEPS_PATH = epath.Path(_cache.parent)
mjx_env.MENAGERIE_PATH = epath.Path(_cache)
mjx_env.ensure_menagerie_exists()

import env.room as room
from env.field import FORWARD_SIGN  # single source of truth for the lin_x sign flip

# ViNL constants (see memory: vinl-env-alignment-facts).
SUCCESS_RADIUS = 0.3235
FOOT_COLLISION_FORCE = 1.0  # N; ViNL feet_step threshold

# 187-point privileged height scan (17 x 11, base frame) -- matches the 652-dim
# teacher's obs layout (env/field.py ObstacleField).
HEIGHT_POINTS_X = jp.arange(-0.8, 0.81, 0.1)  # 17
HEIGHT_POINTS_Y = jp.arange(-0.5, 0.51, 0.1)  # 11

# Default low-level walker per --locomotion choice.
DEFAULT_CHECKPOINTS = {
    "vinl": Path(
        "outputs/teacher/teacher-652-scratch/stage2_d200/checkpoints/000057344000"
    ),
}

PPO_CONFIG = "ppo_network_config.json"
KERNEL_INIT_KEYS = (
    "mean_kernel_init_fn",
    "policy_network_kernel_init_fn",
    "value_network_kernel_init_fn",
)


# --- A* grid planner (copied from legacy/envs/navigation.py, kept self-contained) ---


class GridNavigator:
    """Privileged occupancy-grid A* that emits local lookahead waypoints."""

    def __init__(self, nav_map, lookahead_m=0.8, clearance_m=0.0):
        self.nav_map = nav_map
        start = nav_map.xy_to_cell(nav_map.start)
        goal = nav_map.xy_to_cell(nav_map.goal)
        occupancy = _inflate_occupancy(nav_map.occupancy, clearance_m, nav_map.cell_size)
        self.path_cells = _astar(occupancy, start, goal)
        self.path_xy = np.array(
            [nav_map.cell_to_xy(r, c) for r, c in self.path_cells], dtype=np.float32
        )
        self.lookahead_m = lookahead_m
        # A* returns [start, goal] when no connected path exists (e.g. clearance too
        # large sealed off the corners). That 2-point "path" cuts straight through
        # walls -- surface it loudly rather than silently navigating into a wall.
        self.planning_failed = len(self.path_cells) <= 2 and start != goal
        if self.planning_failed:
            print(
                f"WARNING: A* found no connected path for clearance_m={clearance_m}; "
                "falling back to a straight start->goal line (likely through walls). "
                "Try a smaller --planner-clearance."
            )

    def target(self, xy) -> tuple[float, float]:
        position = np.asarray(xy, dtype=np.float32)
        deltas = self.path_xy - position
        nearest = int(np.argmin(np.linalg.norm(deltas, axis=1)))
        for idx in range(nearest, len(self.path_xy)):
            if np.linalg.norm(self.path_xy[idx] - position) >= self.lookahead_m:
                target = self.path_xy[idx]
                return float(target[0]), float(target[1])
        target = self.path_xy[-1]
        return float(target[0]), float(target[1])

    def path_length(self) -> float:
        diffs = np.diff(self.path_xy, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _astar(occupancy, start, goal):
    free = ~occupancy
    start = _nearest_free(free, start)
    goal = _nearest_free(free, goal)
    frontier = [(0.0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0.0}
    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            break
        for neighbor, step_cost in _neighbors(free, current):
            new_cost = cost_so_far[current] + step_cost
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                priority = new_cost + _heuristic(neighbor, goal)
                heapq.heappush(frontier, (priority, neighbor))
                came_from[neighbor] = current
    if goal not in came_from:
        return [start, goal]
    path = []
    current = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    return path[::-1]


def _inflate_occupancy(occupancy, clearance_m, cell_size):
    if clearance_m <= 0.0:
        return occupancy
    radius = int(np.ceil(clearance_m / cell_size))
    inflated = occupancy.copy()
    occupied = np.argwhere(occupancy)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if np.hypot(dr, dc) * cell_size > clearance_m:
                continue
            shifted = occupied + np.array([dr, dc])
            valid = (
                (shifted[:, 0] >= 0)
                & (shifted[:, 0] < occupancy.shape[0])
                & (shifted[:, 1] >= 0)
                & (shifted[:, 1] < occupancy.shape[1])
            )
            inflated[shifted[valid, 0], shifted[valid, 1]] = True
    return inflated


def _nearest_free(free, cell):
    if free[cell]:
        return cell
    candidates = np.argwhere(free)
    distances = np.linalg.norm(candidates - np.array(cell), axis=1)
    row, col = candidates[int(np.argmin(distances))]
    return int(row), int(col)


def _neighbors(free, cell):
    row, col = cell
    result = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            next_cell = row + dr, col + dc
            if not _is_free(free, next_cell):
                continue
            if dr != 0 and dc != 0:
                if not (_is_free(free, (row + dr, col)) and _is_free(free, (row, col + dc))):
                    continue
                result.append((next_cell, 1.41421356237))
            else:
                result.append((next_cell, 1.0))
    return result


def _is_free(free, cell):
    row, col = cell
    return 0 <= row < free.shape[0] and 0 <= col < free.shape[1] and bool(free[row, col])


def _heuristic(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


# --- Room nav map adapter (over env/room.py's RoomScene) --------------------------


class RoomNavMap:
    """Exposes the occupancy/coordinate interface GridNavigator needs over a RoomScene.

    The cell<->xy math mirrors env/room.py._cell_to_xy exactly, so A* path coordinates
    line up with the compiled MuJoCo world frame.
    """

    def __init__(self, scene: room.RoomScene):
        self.occupancy = scene.occupancy
        self.cell_size = scene.world_size / max(scene.occupancy.shape)
        self.start = tuple(map(float, scene.start))
        self.goal = tuple(map(float, scene.goal))

    def cell_to_xy(self, row, col):
        return room._cell_to_xy(self.occupancy.shape, self.cell_size, row, col)

    def xy_to_cell(self, xy):
        n_rows, n_cols = self.occupancy.shape
        col = int(np.clip(xy[0] / self.cell_size + n_cols / 2.0, 0, n_cols - 1))
        row = int(np.clip(n_rows / 2.0 - xy[1] / self.cell_size, 0, n_rows - 1))
        return row, col


# --- RoomJoystick: the playground Barkour walker, on a walled room model ----------


def _yaw_from_command_sensor(quat):
    w, x, y, z = quat
    return jp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(angle):
    return (angle + jp.pi) % (2.0 * jp.pi) - jp.pi


class RoomJoystick(barkour_joystick.Joystick):
    """Barkour Joystick walker compiled over a room (walls + obstacles + markers +
    cameras), with a privileged 187-dim height scan appended -> 652-dim teacher obs.

    Subclasses the verified playground forward-walker (env/field.py:ObstacleField does
    the same over a flat obstacle plane). The velocity command rides in info["command"]
    exactly as the base _get_obs expects (NOT the ViNL multiply-into-proprio hack -- the
    playground walker takes the command as a real obs entry).
    """

    def __init__(self, scene: room.RoomScene, config=None, config_overrides=None):
        self._scene = scene
        mjx_env.MjxEnv.__init__(
            self, config or barkour_joystick.default_config(), config_overrides
        )

        # Rebuild the room's spec from env/room.py's builders, then add the per-foot
        # floor-contact sensors the base Joystick.step needs (compiled-in, like
        # ObstacleField). env/room.py's build_room compiles without those sensors, so
        # we assemble the spec here rather than reuse its compiled model.
        cell = scene.world_size / max(scene.occupancy.shape)
        bounds = room._interior_bounds(scene.occupancy, cell)
        xml_path = mjx_env.MENAGERIE_PATH / "google_barkour_vb" / "scene_mjx.xml"
        spec = mujoco.MjSpec.from_file(
            xml_path.as_posix(), assets=barkour_joystick.get_assets()
        )
        self._add_floor_contact_sensors(spec)
        room._add_walls(spec, scene.occupancy, cell, scene.wall_height)
        room._add_markers(spec, scene.start, scene.goal)
        room._add_cameras(spec, bounds, scene.wall_height, scene.start, scene.goal)
        # Reuse the obstacles already placed in the scene (read back from its model) so
        # the height grid and the rendered/colliding obstacles agree.
        self._add_scene_obstacles(spec, scene)

        mj_model = spec.compile()
        mj_model.opt.timestep = self._config.sim_dt
        mj_model.vis.global_.offwidth = 1920
        mj_model.vis.global_.offheight = 1080

        self._mj_model = mj_model
        self._mjx_model = mjx.put_model(mj_model, impl=self._config.impl)
        self._floor_geom_id = mj_model.geom("floor").id
        self._foot_geom_ids = jp.array(
            [mj_model.geom(n).id for n in barkour_joystick._FEET_GEOMS], dtype=jp.int32
        )

        grid, gcell = _height_grid_from_model(mj_model, scene.world_size)
        self._height_grid = jp.array(grid)
        self._grid_cell = gcell
        px, py = jp.meshgrid(HEIGHT_POINTS_X, HEIGHT_POINTS_Y, indexing="xy")
        self._height_points = jp.stack([px.reshape(-1), py.reshape(-1)], axis=-1)
        self._post_init()

        # Spawn Barkour standing at the room start. The base reset uses self._init_q
        # (set from the keyframe in _post_init, XY=0), so override its XY here -- editing
        # qpos0 alone is ignored by the MJX reset path.
        self._base = room._find_free_joint_qpos_adr(mj_model)
        self._init_q = self._init_q.at[self._base].set(scene.start[0])
        self._init_q = self._init_q.at[self._base + 1].set(scene.start[1])

    def _add_floor_contact_sensors(self, spec):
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

    def _add_scene_obstacles(self, spec, scene):
        """Copy the scene's obstacle_* box geoms (pos/size) into our spec."""
        m = scene.mj_model
        for i in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
            if not name or not name.startswith("obstacle_"):
                continue
            spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=m.geom_pos[i].tolist(),
                size=m.geom_size[i].tolist(),
                rgba=[0.4, 0.4, 0.42, 1.0],
                contype=1, conaffinity=1, condim=3,
            )

    # --- ViNL teacher obs (465 proprio history + 187 height scan = 652) -----------

    def _get_obs(self, data, info, obs_history, rng):
        proprio = super()._get_obs(data, info, obs_history[: 15 * 31], rng)
        return jp.concatenate([proprio, self.height_scan(data)])

    def command_frame_yaw(self, data):
        return _yaw_from_command_sensor(self._get_sensor_data(data, "orientation"))

    def height_scan(self, data):
        yaw = self.command_frame_yaw(data)
        cos_y, sin_y = jp.cos(yaw), jp.sin(yaw)
        px, py = self._height_points[:, 0], self._height_points[:, 1]
        wx = data.qpos[0] + cos_y * px - sin_y * py
        wy = data.qpos[1] + sin_y * px + cos_y * py
        return jp.clip(data.qpos[2] - 0.5 - self._sample_height(wx, wy), -1.0, 1.0)

    def _sample_height(self, x, y):
        n = self._height_grid.shape[0]
        col = jp.clip(
            jp.floor((x + n * self._grid_cell / 2.0) / self._grid_cell), 0, n - 1
        ).astype(jp.int32)
        row = jp.clip(
            jp.floor((n * self._grid_cell / 2.0 - y) / self._grid_cell), 0, n - 1
        ).astype(jp.int32)
        return self._height_grid[row, col]

    # --- command bridge: world waypoint -> [lin_x, 0, yaw] ------------------------
    # Barkour's command frame is the robot's BACKWARD direction: command_frame_yaw
    # returns head_yaw + pi, and a POSITIVE joystick lin_vel_x moves the robot
    # BACKWARD (head trails) -- see env/field.py FORWARD_SIGN. The teacher was
    # trained under that convention, so to walk HEAD-FIRST toward a waypoint we
    # steer on the true HEAD yaw (command_frame_yaw - pi) and emit a NEGATIVE
    # lin_x (= FORWARD_SIGN * speed). Earlier this used command_frame_yaw directly,
    # which made the robot moonwalk to the goal (correct displacement, head trailing).

    def head_yaw(self, data):
        return _wrap_angle(self.command_frame_yaw(data) - jp.pi)

    def command_to_xy(self, data, target_xy):
        xy = data.qpos[:2]
        delta = jp.array(target_xy) - xy
        distance = jp.linalg.norm(delta)
        desired_heading = jp.arctan2(delta[1], delta[0])
        heading_error = _wrap_angle(desired_heading - self.head_yaw(data))
        alignment = jp.clip(jp.cos(heading_error), 0.0, 1.0)
        speed = jp.clip(distance * 0.8, 0.0, 1.0) * alignment
        lin_x = FORWARD_SIGN * speed  # negative = head-first forward
        yaw = jp.clip(heading_error * 2.0, -1.0, 1.0)
        return jp.array([lin_x, 0.0, yaw])

    def foot_obstacle_collisions(self, data):
        contact = data._impl.contact
        nf = jp.where(
            contact.efc_address >= 0,
            jp.abs(data._impl.efc_force[contact.efc_address]),
            0.0,
        )
        is_foot = jp.isin(contact.geom1, self._foot_geom_ids) | jp.isin(
            contact.geom2, self._foot_geom_ids
        )
        is_floor = (contact.geom1 == self._floor_geom_id) | (
            contact.geom2 == self._floor_geom_id
        )
        return jp.sum(is_foot & ~is_floor & (nf > FOOT_COLLISION_FORCE)).astype(jp.int32)


def _height_grid_from_model(mj_model, world_size, cell=0.05):
    """Rasterize a per-cell max obstacle/wall height grid from the compiled geoms."""
    n = int(round(world_size / cell))
    grid = np.zeros((n, n), dtype=np.float32)
    half = world_size / 2.0
    for i in range(mj_model.ngeom):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, i)
        if not name or not (name.startswith("wall_") or name.startswith("obstacle_")):
            continue
        cx, cy, _ = mj_model.geom_pos[i]
        hx, hy, hh = mj_model.geom_size[i]
        height = 2.0 * hh
        c0 = int(np.clip((cx - hx + half) / cell, 0, n - 1))
        c1 = int(np.clip((cx + hx + half) / cell, 0, n))
        r0 = int(np.clip((half - (cy + hy)) / cell, 0, n - 1))
        r1 = int(np.clip((half - (cy - hy)) / cell, 0, n))
        if c0 < c1 and r0 < r1:
            block = grid[r0:r1, c0:c1]
            np.maximum(block, height, out=block)
    return grid, cell


# --- low-level walker checkpoint loading (pattern from _render_teacher.py) ---------


def _resolve_checkpoint(path: Path) -> Path:
    path = Path(path).resolve()
    if (path / PPO_CONFIG).exists():
        return path
    cands = [c for c in path.rglob("*") if c.is_dir() and (c / PPO_CONFIG).exists()]
    if not cands:
        raise FileNotFoundError(f"No Brax checkpoint under {path}")
    return max(cands, key=lambda c: int(c.name) if c.name.isdigit() else -1)


def _load_ppo_config(config_path: Path):
    cfg = json.loads(config_path.read_text())
    kwargs = cfg["network_factory_kwargs"]
    if isinstance(kwargs.get("activation"), str):
        kwargs["activation"] = brax_networks.ACTIVATION[kwargs["activation"]]
    for key in KERNEL_INIT_KEYS:
        value = kwargs.get(key)
        if value is None:
            kwargs.pop(key, None)
        elif isinstance(value, str):
            kwargs[key] = brax_networks.KERNEL_INITIALIZER[value]
    return config_dict.create(**cfg)


def _load_policy(checkpoint_path: Path, observation_size, action_size):
    path = _resolve_checkpoint(checkpoint_path)
    cfg = _load_ppo_config(path / PPO_CONFIG)
    with cfg.ignore_type():
        cfg.observation_size = observation_size
        cfg.action_size = action_size
    network = brax_checkpoint.get_network(cfg, ppo_networks.make_ppo_networks)
    params = brax_checkpoint.load(path)
    inference_fn = ppo_networks.make_inference_fn(network)(params, deterministic=True)
    print(f"Loaded low-level walker checkpoint: {path}")
    return jax.jit(inference_fn)


def load_walker(locomotion: str, checkpoint, observation_size, action_size):
    if locomotion == "lewmnl":
        raise NotImplementedError(
            "LeWM low-level walker not trained yet. The --locomotion lewmnl interface "
            "is reserved; pass a LeWM walker checkpoint once one exists."
        )
    if locomotion != "vinl":
        raise ValueError(f"Unknown --locomotion {locomotion!r}")
    ckpt = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINTS["vinl"]
    if not Path(ckpt).exists():
        raise FileNotFoundError(
            f"Walker checkpoint not found: {ckpt}. Pass --checkpoint to override."
        )
    return _load_policy(ckpt, observation_size, action_size)


# --- rollout + metrics ------------------------------------------------------------


def run_episode(env, navigator, policy, args):
    """One navigation attempt. Returns (metrics dict, list of rendered states)."""
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    collisions = jax.jit(env.foot_obstacle_collisions)
    goal = np.array(env._scene.goal, dtype=np.float32)

    state = reset(jax.random.PRNGKey(args.seed))
    states = [state]
    prev_xy = np.asarray(state.data.qpos[:2])
    dist_traveled = 0.0
    feet_collisions = 0
    command = jp.zeros(3)
    success = False
    num_steps = 0

    for i in range(args.steps):
        xy = np.asarray(state.data.qpos[:2])
        if i % args.nav_interval == 0:
            target = navigator.target(xy)
            command = env.command_to_xy(state.data, target)
        # Stop commanding once inside the success radius.
        if float(np.linalg.norm(xy - goal)) <= SUCCESS_RADIUS:
            command = jp.zeros(3)
        info = {**state.info, "command": command, "step": jp.int32(1)}
        state = state.replace(info=info)
        action = policy(state.obs, jax.random.PRNGKey(0))[0]
        state = step(state, action)
        num_steps += 1

        new_xy = np.asarray(state.data.qpos[:2])
        dist_traveled += float(np.linalg.norm(new_xy - prev_xy))
        prev_xy = new_xy
        feet_collisions += int(collisions(state.data))
        states.append(state)

        if float(np.linalg.norm(new_xy - goal)) <= SUCCESS_RADIUS:
            success = True
            break

    final_rho = float(np.linalg.norm(prev_xy - goal))
    shortest = navigator.shortest_len
    spl = (
        float(success) * shortest / max(dist_traveled, shortest)
        if shortest > 0
        else float(success)
    )
    metrics = {
        "success": float(success),
        "spl": spl,
        "final_rho": final_rho,
        "dist_traveled": dist_traveled,
        "feet_collisions": feet_collisions,
        "feet_collisions_per_meter": feet_collisions / max(dist_traveled, 1e-6),
        "num_steps": num_steps,
        "shortest_path_len": shortest,
    }
    return metrics, states


# --- 2x2 fixed-camera render (mirrors _render_init.py / env/room.py cameras) -------

CAMS = ["wall_mid", "top_down", "corner_bl", "corner_br"]


def render_video(env, states, args, out_path):
    model = env.mj_model
    h = w = args.size
    renderer = mujoco.Renderer(model, height=h, width=w)
    data = mujoco.MjData(model)

    def pane(cam):
        renderer.update_scene(data, camera=cam)
        return renderer.render().copy()

    frames = []
    for state in states[:: args.render_every]:
        data.qpos[:] = np.asarray(state.data.qpos)
        data.qvel[:] = np.asarray(state.data.qvel)
        mujoco.mj_forward(model, data)
        panes = [pane(c) for c in CAMS]
        top = np.concatenate([panes[0], panes[1]], axis=1)
        bot = np.concatenate([panes[2], panes[3]], axis=1)
        frames.append(np.concatenate([top, bot], axis=0))
    renderer.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out_path, frames, fps=args.fps, macro_block_size=1)
    return len(frames)


def _clearance_map(occupancy, cell_size):
    """Per-free-cell distance (m) to the nearest occupied cell, via a BFS-style
    distance transform. Used to spawn start/goal away from walls -- Barkour gets
    pinned against a wall corner and cannot walk out (verified)."""
    from scipy import ndimage

    free = ~occupancy
    # distance_transform_edt gives distance (in cells) to nearest False (occupied).
    return ndimage.distance_transform_edt(free) * cell_size


def _well_cleared_point(occupancy, cell_size, corner, min_clearance):
    """Free cell near a named interior corner with >= min_clearance to any wall.
    Falls back to the most-cleared cell near the corner if none qualifies."""
    rows, cols = np.where(occupancy)
    rmin, rmax, cmin, cmax = rows.min(), rows.max(), cols.min(), cols.max()
    target = {
        "bottom_left": (rmax, cmin),
        "bottom_right": (rmax, cmax),
    }[corner]
    clearance = _clearance_map(occupancy, cell_size)
    free = np.argwhere(~occupancy)
    inside = (
        (free[:, 0] >= rmin) & (free[:, 0] <= rmax)
        & (free[:, 1] >= cmin) & (free[:, 1] <= cmax)
    )
    free = free[inside]
    cl = clearance[free[:, 0], free[:, 1]]
    ok = free[cl >= min_clearance]
    pool = ok if len(ok) else free
    # Among qualifying cells, choose the one closest to the corner.
    d = np.abs(pool[:, 0] - target[0]) + np.abs(pool[:, 1] - target[1])
    r, c = pool[int(np.argmin(d))]
    return room._cell_to_xy(occupancy.shape, cell_size, int(r), int(c))


def main():
    args = _parse_args()

    # Fail fast on an unavailable walker before building the scene/env.
    if args.locomotion == "lewmnl":
        raise NotImplementedError(
            "LeWM low-level walker not trained yet. The --locomotion lewmnl interface "
            "is reserved; pass a LeWM walker checkpoint once one exists."
        )

    # Pick start/goal with wall clearance so the walker is not pinned in a corner.
    occ = room._load_occupancy(args.map)
    cell = args.world_size / max(occ.shape)
    start = _well_cleared_point(occ, cell, "bottom_left", args.spawn_clearance)
    goal = _well_cleared_point(occ, cell, "bottom_right", args.spawn_clearance)

    scene = room.build_room(
        map_path=args.map,
        world_size=args.world_size,
        start=start,
        goal=goal,
        num_obstacles=args.num_obstacles,
        obstacle_seed=args.seed,
    )
    nav_map = RoomNavMap(scene)

    navigator = GridNavigator(
        nav_map, lookahead_m=args.lookahead, clearance_m=args.planner_clearance
    )
    # SPL denominator: geometric shortest path on the UN-inflated grid (grid-A*
    # geodesic approximation, not Habitat's geodesic).
    shortest_nav = GridNavigator(nav_map, lookahead_m=args.lookahead, clearance_m=0.0)
    navigator.shortest_len = shortest_nav.path_length()

    env = RoomJoystick(
        scene,
        config_overrides={
            "episode_length": args.steps + 1,
            "impl": "jax",
            "obs_noise": 0.0,
        },
    )
    policy = load_walker(args.locomotion, args.checkpoint, env.observation_size, env.action_size)

    metrics, states = run_episode(env, navigator, policy, args)

    map_name = Path(args.map).stem
    run = f"{map_name}_{args.locomotion}_seed{args.seed}"
    out_dir = Path(args.output_dir)
    (out_dir / run).mkdir(parents=True, exist_ok=True)
    (out_dir / run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    _append_benchmark(out_dir / "benchmark.csv", map_name, args, metrics)

    n_frames = 0
    if not args.no_video:
        video = Path(args.video_dir) / f"{run}.mp4"
        n_frames = render_video(env, states, args, video)

    print("\n========== navigation episode ==========")
    print(f"map={map_name}  locomotion={args.locomotion}  steps={metrics['num_steps']}")
    print(f"success                  : {metrics['success']}")
    print(f"SPL                      : {metrics['spl']:.3f}")
    print(f"final rho (to goal)      : {metrics['final_rho']:.3f} m "
          f"(success radius {SUCCESS_RADIUS})")
    print(f"dist_traveled            : {metrics['dist_traveled']:.2f} m")
    print(f"shortest_path_len (A*)   : {metrics['shortest_path_len']:.2f} m")
    print(f"feet_collisions          : {metrics['feet_collisions']}")
    print(f"feet_collisions_per_meter: {metrics['feet_collisions_per_meter']:.3f}")
    if not args.no_video:
        print(f"video: {Path(args.video_dir) / (run + '.mp4')} ({n_frames} frames)")


def _append_benchmark(csv_path, map_name, args, metrics):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "map", "locomotion", "seed", "success", "spl", "dist_traveled",
        "feet_collisions", "feet_collisions_per_meter", "num_steps", "final_rho",
    ]
    row = {
        "map": map_name, "locomotion": args.locomotion, "seed": args.seed,
        **{k: metrics[k] for k in
           ["success", "spl", "dist_traveled", "feet_collisions",
            "feet_collisions_per_meter", "num_steps", "final_rho"]},
    }
    exists = csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--locomotion", choices=["vinl", "lewmnl"], required=True,
                   help="Which low-level walker drives the A* commands.")
    p.add_argument("--checkpoint", default=None,
                   help="Override the low-level walker checkpoint dir.")
    p.add_argument("--map", default=str(room.DEFAULT_MAP), help="ViNL PNG floorplan.")
    p.add_argument("--world-size", type=float, default=8.0)
    p.add_argument("--num-obstacles", type=int, default=0,
                   help="0 = clean room; >0 scatters small floor clutter.")
    p.add_argument("--planner-clearance", type=float, default=0.15,
                   help="A* occupancy inflation (m) ~= Barkour body half-width. Larger "
                        "values can seal off corner start/goal cells (no path).")
    p.add_argument("--spawn-clearance", type=float, default=0.6,
                   help="Min distance (m) from start/goal to the nearest wall. Barkour "
                        "gets pinned against corner walls below ~0.5m and cannot walk out.")
    p.add_argument("--lookahead", type=float, default=0.8)
    p.add_argument("--nav-interval", type=int, default=25,
                   help="Steps between A* command refreshes (ViNL polls at 25).")
    p.add_argument("--steps", type=int, default=1500, help="Max control steps.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=480, help="Per-pane HxW.")
    p.add_argument("--render-every", type=int, default=2)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--output-dir", default="outputs/navigation")
    p.add_argument("--video-dir", default="outputs/video1")
    return p.parse_args()


if __name__ == "__main__":
    main()
