"""Indoor room scene for navigation (video1).

Builds the Barkour scene with: room walls loaded from a ViNL PNG map, a handful
of small scattered floor obstacles, Barkour spawned at the start, a green disc
start marker and a red disc goal marker (flat cylinders on the floor), plus four
FIXED world cameras for the 2x2 navigation video:

  - "wall_mid":  mounted mid-height on a wall midway between start and goal,
                 looking across the room.
  - "top_down":  high above the room centre looking straight down (overview).
  - "corner_bl": ceiling corner at the room's bottom-left; Barkour recedes from it.
  - "corner_br": ceiling corner at the room's bottom-right (near the goal);
                 Barkour approaches it.

This module only builds the static scene (no policy). Run env/room.py logic via
the navigation entrypoint or the init renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.barkour import joystick as barkour_joystick


DEFAULT_MAP = Path("references/ViNL/resources/maps/map1.png")


@dataclass(frozen=True)
class RoomScene:
    mj_model: mujoco.MjModel
    world_size: float
    wall_height: float
    start: tuple[float, float]
    goal: tuple[float, float]
    occupancy: np.ndarray


def build_room(
    map_path: Path | str = DEFAULT_MAP,
    *,
    world_size: float = 8.0,
    wall_height: float = 0.5,
    start: tuple[float, float] | None = None,
    goal: tuple[float, float] | None = None,
    num_obstacles: int = 200,
    obstacle_seed: int = 0,
) -> RoomScene:
    """Compile a static Barkour-in-room MuJoCo model. No policy is loaded.

    start/goal/obstacles are all placed inside the ROOM INTERIOR (the bounding
    box of the wall pixels), not the nominal world bounds -- the PNG walls do not
    fill the full world_size, so anchoring to it puts things outside the room.
    """
    occupancy = _load_occupancy(map_path)
    cell = world_size / max(occupancy.shape)
    bounds = _interior_bounds(occupancy, cell)  # (x_lo, x_hi, y_lo, y_hi)

    # Default start/goal: interior bottom-left and bottom-right free cells.
    if start is None:
        start = _free_point(occupancy, cell, bounds, "bottom_left")
    if goal is None:
        goal = _free_point(occupancy, cell, bounds, "bottom_right")

    xml_path = mjx_env.MENAGERIE_PATH / "google_barkour_vb" / "scene_mjx.xml"
    spec = mujoco.MjSpec.from_file(xml_path.as_posix(), assets=barkour_joystick.get_assets())

    _add_walls(spec, occupancy, cell, wall_height)
    _add_obstacles(spec, occupancy, cell, bounds, start, goal, num_obstacles, obstacle_seed)
    _add_markers(spec, start, goal)
    _add_cameras(spec, bounds, wall_height, start, goal)

    mj_model = spec.compile()
    mj_model.vis.global_.offwidth = 1920
    mj_model.vis.global_.offheight = 1080

    # Spawn Barkour at the start in its standing 'home' pose (keyframe), only
    # overriding XY. qpos0 defaults to z=0 (collapsed into the floor), so we must
    # start from the keyframe which has the correct standing height + joint angles.
    home = mj_model.key_qpos[0].copy() if mj_model.nkey > 0 else mj_model.qpos0.copy()
    base = _find_free_joint_qpos_adr(mj_model)
    home[base] = start[0]
    home[base + 1] = start[1]
    mj_model.qpos0[:] = home

    return RoomScene(mj_model, world_size, wall_height, start, goal, occupancy)


def _load_occupancy(map_path: Path | str) -> np.ndarray:
    alpha = np.asarray(Image.open(Path(map_path)).convert("RGBA"))[..., 3]
    return alpha > 0


def _cell_to_xy(shape, cell, r, c) -> tuple[float, float]:
    n_rows, n_cols = shape
    return ((c + 0.5 - n_cols / 2.0) * cell, (n_rows / 2.0 - r - 0.5) * cell)


def _interior_bounds(occupancy, cell) -> tuple[float, float, float, float]:
    """Bounding box (x_lo, x_hi, y_lo, y_hi) of the wall pixels = room extent."""
    rows, cols = np.where(occupancy)
    x_lo, y_hi = _cell_to_xy(occupancy.shape, cell, rows.min(), cols.min())
    x_hi, y_lo = _cell_to_xy(occupancy.shape, cell, rows.max(), cols.max())
    return x_lo, x_hi, y_lo, y_hi


def _free_point(occupancy, cell, bounds, where) -> tuple[float, float]:
    """A free cell near a named interior corner."""
    rows, cols = np.where(occupancy)
    rmin, rmax, cmin, cmax = rows.min(), rows.max(), cols.min(), cols.max()
    targets = {
        "bottom_left": (rmax - 3, cmin + 3),
        "bottom_right": (rmax - 3, cmax - 3),
    }[where]
    free = np.argwhere(~occupancy)
    inside = (
        (free[:, 0] >= rmin) & (free[:, 0] <= rmax)
        & (free[:, 1] >= cmin) & (free[:, 1] <= cmax)
    )
    free = free[inside]
    d = np.abs(free[:, 0] - targets[0]) + np.abs(free[:, 1] - targets[1])
    r, c = free[int(np.argmin(d))]
    return _cell_to_xy(occupancy.shape, cell, r, c)


def _add_walls(spec, occupancy, cell, wall_height) -> None:
    """Walls from occupied pixels, merged into horizontal runs per row (boxes)."""
    n_rows, n_cols = occupancy.shape
    idx = 0
    for row in range(n_rows):
        col = 0
        while col < n_cols:
            if not occupancy[row, col]:
                col += 1
                continue
            start_col = col
            while col < n_cols and occupancy[row, col]:
                col += 1
            x = ((start_col + col) / 2.0 - n_cols / 2.0) * cell
            y = (n_rows / 2.0 - row - 0.5) * cell
            half_x = max((col - start_col) * cell / 2.0, cell / 2.0)
            spec.worldbody.add_geom(
                name=f"wall_{idx:04d}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[x, y, wall_height / 2.0],
                size=[half_x, cell / 2.0, wall_height / 2.0],
                rgba=[0.55, 0.55, 0.58, 1.0],
                contype=1, conaffinity=1, condim=3,
            )
            idx += 1


def _add_obstacles(spec, occupancy, cell, bounds, start, goal, n, seed) -> None:
    """Scatter small low floor obstacles inside the room interior, in free space,
    clear of start/goal."""
    rng = np.random.default_rng(seed)
    n_rows, n_cols = occupancy.shape
    x_lo, x_hi, y_lo, y_hi = bounds
    placed = 0
    attempts = 0
    while placed < n and attempts < n * 100:
        attempts += 1
        x = float(rng.uniform(x_lo + 0.3, x_hi - 0.3))
        y = float(rng.uniform(y_lo + 0.3, y_hi - 0.3))
        if np.hypot(x - start[0], y - start[1]) < 0.8:
            continue
        if np.hypot(x - goal[0], y - goal[1]) < 0.8:
            continue
        col = int(np.clip(x / cell + n_cols / 2.0, 0, n_cols - 1))
        row = int(np.clip(n_rows / 2.0 - y / cell, 0, n_rows - 1))
        if occupancy[row, col]:
            continue
        sx, sy = float(rng.uniform(0.02, 0.06)), float(rng.uniform(0.02, 0.06))
        spec.worldbody.add_geom(
            name=f"obstacle_{placed:04d}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, 0.06],
            size=[sx, sy, 0.02],
            rgba=[0.4, 0.4, 0.42, 1.0],
            contype=1, conaffinity=1, condim=3,
        )
        placed += 1


def _add_markers(spec, start, goal) -> None:
    """Flat disc markers (cylinders) on the floor: green start, red goal."""
    for name, (x, y), rgba in (
        ("start_marker", start, [0.1, 0.75, 0.1, 1.0]),
        ("goal_marker", goal, [0.85, 0.1, 0.1, 1.0]),
    ):
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, y, 0.01],
            size=[0.25, 0.01, 0.0],  # radius 0.25m, half-height 1cm: a flat disc
            rgba=rgba,
            contype=0, conaffinity=0,  # visual only, no collision
        )


def _look_at_quat(cam_pos, target) -> list[float]:
    """Quaternion orienting a MuJoCo camera (looks down its -z) at `target`."""
    cam_pos = np.asarray(cam_pos, float)
    forward = np.asarray(target, float) - cam_pos
    forward /= np.linalg.norm(forward) + 1e-9
    z = -forward  # camera looks down -z
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z); x /= np.linalg.norm(x) + 1e-9
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    return quat.tolist()


def _add_cameras(spec, bounds, wall_height, start, goal) -> None:
    x_lo, x_hi, y_lo, y_hi = bounds
    cx, cy = (x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0  # room interior centre
    mx, my = (start[0] + goal[0]) / 2.0, (start[1] + goal[1]) / 2.0
    span = max(x_hi - x_lo, y_hi - y_lo)
    h = wall_height + span * 0.7  # ceiling-corner height (over the 0.5m walls)
    # The start->goal path runs along the bottom (y ~ y_lo). Put wall_mid on the
    # SAME (bottom) side as the path so it faces the robot as it traverses.
    cams = {
        "wall_mid": ([mx, y_lo, wall_height + 0.5], [mx, my + 2, 0.5], 80.0),
        "top_down": ([cx, cy, span], [cx, cy, 0.001], 65.0),
        # Top corners, aimed at the interior centre so the whole room is framed.
        "corner_bl": ([x_lo, y_lo, wall_height + 0.5], [cx, cy, 0.2], 80.0),
        "corner_br": ([x_hi, y_lo, wall_height + 0.5], [cx, cy, 0.2], 80.0),
    }
    for name, (pos, target, fovy) in cams.items():
        spec.worldbody.add_camera(
            name=name, pos=pos, quat=_look_at_quat(pos, target), fovy=fovy
        )


def _find_free_joint_qpos_adr(mj_model) -> int:
    for j in range(mj_model.njnt):
        if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            return mj_model.jnt_qposadr[j]
    raise RuntimeError("No free joint found for the robot base.")
