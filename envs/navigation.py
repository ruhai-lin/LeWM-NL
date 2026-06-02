"""Grid planners for ViNL-style velocity-command navigation."""

from __future__ import annotations

import heapq

import numpy as np

from envs.terrain import TerrainMap


class GridNavigator:
    """A privileged map navigator that emits local waypoint targets."""

    def __init__(self, terrain: TerrainMap, lookahead_m: float = 0.8):
        self.terrain = terrain
        start = terrain.xy_to_cell(terrain.episode.start)
        goal = terrain.xy_to_cell(terrain.episode.goal)
        self.path_cells = _astar(terrain.occupancy, start, goal)
        self.path_xy = np.array(
            [terrain.cell_to_xy(row, col) for row, col in self.path_cells],
            dtype=np.float32,
        )
        self.lookahead_m = lookahead_m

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


def _astar(
    occupancy: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> list[tuple[int, int]]:
    free = ~occupancy
    start = _nearest_free(free, start)
    goal = _nearest_free(free, goal)
    frontier: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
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
    current: tuple[int, int] | None = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    return path[::-1]


def _nearest_free(free: np.ndarray, cell: tuple[int, int]) -> tuple[int, int]:
    if free[cell]:
        return cell
    candidates = np.argwhere(free)
    distances = np.linalg.norm(candidates - np.array(cell), axis=1)
    row, col = candidates[int(np.argmin(distances))]
    return int(row), int(col)


def _neighbors(
    free: np.ndarray, cell: tuple[int, int]
) -> list[tuple[tuple[int, int], float]]:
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


def _is_free(free: np.ndarray, cell: tuple[int, int]) -> bool:
    row, col = cell
    return 0 <= row < free.shape[0] and 0 <= col < free.shape[1] and bool(free[row, col])


def _heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))
