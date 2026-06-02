"""ViNL-style 2D maps converted to simple MuJoCo obstacle fields."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_MAP = Path("references/ViNL/resources/maps/Adrian_0.png")


@dataclass(frozen=True)
class BoxObstacle:
    center: tuple[float, float]
    half_size: tuple[float, float]
    height: float


@dataclass(frozen=True)
class Episode:
    start: tuple[float, float]
    goal: tuple[float, float]


@dataclass(frozen=True)
class TerrainMap:
    name: str
    map_path: Path
    occupancy: np.ndarray
    cell_size: float
    world_size: float
    wall_height: float
    obstacles: tuple[BoxObstacle, ...]
    episode: Episode

    def cell_to_xy(self, row: int, col: int) -> tuple[float, float]:
        n_rows, n_cols = self.occupancy.shape
        x = (col + 0.5 - n_cols / 2.0) * self.cell_size
        y = (n_rows / 2.0 - row - 0.5) * self.cell_size
        return float(x), float(y)

    def xy_to_cell(self, xy: tuple[float, float]) -> tuple[int, int]:
        n_rows, n_cols = self.occupancy.shape
        col = int(np.clip(xy[0] / self.cell_size + n_cols / 2.0, 0, n_cols - 1))
        row = int(np.clip(n_rows / 2.0 - xy[1] / self.cell_size, 0, n_rows - 1))
        return row, col


def load_map(
    map_path: Path | str = DEFAULT_MAP,
    *,
    world_size: float = 12.0,
    wall_height: float = 0.7,
    seed: int = 1,
    start: tuple[float, float] | None = None,
    goal: tuple[float, float] | None = None,
) -> TerrainMap:
    path = Path(map_path)
    image = Image.open(path).convert("RGBA")
    alpha = np.asarray(image)[..., 3]
    occupancy = alpha > 0
    cell_size = world_size / max(occupancy.shape)
    obstacles = tuple(_row_run_obstacles(occupancy, cell_size, wall_height))
    episode = _make_episode(occupancy, cell_size, seed, start, goal)
    return TerrainMap(
        name=path.stem,
        map_path=path,
        occupancy=occupancy,
        cell_size=cell_size,
        world_size=world_size,
        wall_height=wall_height,
        obstacles=obstacles,
        episode=episode,
    )


def _row_run_obstacles(
    occupancy: np.ndarray, cell_size: float, wall_height: float
) -> list[BoxObstacle]:
    obstacles: list[BoxObstacle] = []
    n_rows, n_cols = occupancy.shape
    for row in range(n_rows):
        col = 0
        while col < n_cols:
            if not occupancy[row, col]:
                col += 1
                continue
            start_col = col
            while col < n_cols and occupancy[row, col]:
                col += 1
            end_col = col
            x = ((start_col + end_col) / 2.0 - n_cols / 2.0) * cell_size
            y = (n_rows / 2.0 - row - 0.5) * cell_size
            half_x = max((end_col - start_col) * cell_size / 2.0, cell_size / 2.0)
            half_y = cell_size / 2.0
            obstacles.append(
                BoxObstacle(
                    center=(float(x), float(y)),
                    half_size=(float(half_x), float(half_y)),
                    height=wall_height,
                )
            )
    return obstacles


def _make_episode(
    occupancy: np.ndarray,
    cell_size: float,
    seed: int,
    start: tuple[float, float] | None,
    goal: tuple[float, float] | None,
) -> Episode:
    if start is not None and goal is not None:
        return Episode(start=start, goal=goal)

    free = np.argwhere(~occupancy)
    if len(free) < 2:
        raise ValueError("Map must contain at least two free cells.")

    rng = np.random.default_rng(seed)
    sample_count = min(512, len(free))
    sample = free[rng.choice(len(free), sample_count, replace=False)]
    xy = np.array([_cell_to_xy(occupancy.shape, cell_size, r, c) for r, c in sample])
    deltas = xy[:, None, :] - xy[None, :, :]
    distances = np.linalg.norm(deltas, axis=-1)
    i, j = np.unravel_index(np.argmax(distances), distances.shape)
    auto_start = tuple(float(v) for v in xy[i])
    auto_goal = tuple(float(v) for v in xy[j])
    return Episode(start=start or auto_start, goal=goal or auto_goal)


def _cell_to_xy(
    shape: tuple[int, int], cell_size: float, row: int, col: int
) -> tuple[float, float]:
    n_rows, n_cols = shape
    x = (col + 0.5 - n_cols / 2.0) * cell_size
    y = (n_rows / 2.0 - row - 0.5) * cell_size
    return float(x), float(y)
