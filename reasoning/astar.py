"""
Standard A* pathfinder on a 2-D occupancy grid with diagonal movement.

Grid cells with value >= 0.5 are treated as obstacles.
Diagonal moves cost sqrt(2) ≈ 1.414; cardinal moves cost 1.0.
The heuristic is the Euclidean distance to the goal.
"""
from __future__ import annotations

import heapq
import math


def astar(
    grid: "np.ndarray",  # annotated as string to avoid a hard numpy import at module level
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    """Return a list of (row, col) cells from start to goal, or [] if no path.

    Parameters
    ----------
    grid:
        2-D numpy array (or any object supporting ``grid[r, c]``).
        Cells >= 0.5 are obstacles.
    start:
        (row, col) of the start cell.
    goal:
        (row, col) of the goal cell.
    """
    import numpy as np  # local import – safe to call from any context

    rows, cols = grid.shape

    def in_bounds(r: int, c: int) -> bool:
        return 0 <= r < rows and 0 <= c < cols

    def is_free(r: int, c: int) -> bool:
        return float(grid[r, c]) < 0.5

    # If start or goal is blocked, return empty
    if not in_bounds(*start) or not in_bounds(*goal):
        return []
    if not is_free(*goal):
        return []
    if start == goal:
        return [start]

    SQRT2 = math.sqrt(2.0)

    # 8-connected neighbourhood: (dr, dc, cost)
    NEIGHBOURS = [
        (-1,  0, 1.0),
        ( 1,  0, 1.0),
        ( 0, -1, 1.0),
        ( 0,  1, 1.0),
        (-1, -1, SQRT2),
        (-1,  1, SQRT2),
        ( 1, -1, SQRT2),
        ( 1,  1, SQRT2),
    ]

    def heuristic(r: int, c: int) -> float:
        return math.hypot(goal[0] - r, goal[1] - c)

    # open heap: (f, g, r, c)
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    open_heap: list[tuple[float, float, int, int]] = []
    heapq.heappush(open_heap, (heuristic(*start), 0.0, start[0], start[1]))

    while open_heap:
        f, g, r, c = heapq.heappop(open_heap)
        current = (r, c)

        if current == goal:
            # Reconstruct path
            path: list[tuple[int, int]] = []
            node = goal
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.append(start)
            path.reverse()
            return path

        # Skip if we already found a better path to this cell
        if g > g_score.get(current, math.inf):
            continue

        for dr, dc, cost in NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not in_bounds(nr, nc) or not is_free(nr, nc):
                continue
            neighbour = (nr, nc)
            new_g = g + cost
            if new_g < g_score.get(neighbour, math.inf):
                g_score[neighbour] = new_g
                came_from[neighbour] = current
                f_new = new_g + heuristic(nr, nc)
                heapq.heappush(open_heap, (f_new, new_g, nr, nc))

    return []  # no path found
