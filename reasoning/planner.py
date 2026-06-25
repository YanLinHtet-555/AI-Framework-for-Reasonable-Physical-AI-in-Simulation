"""
AStarPlanner: ReasoningLayer that uses A* on a local occupancy grid to generate
velocity commands toward a navigation goal.
"""
from __future__ import annotations

import math

import numpy as np

from reasoning.astar import astar
from reasoning.base import Action, ActionType, Goal, GoalType, ReasoningLayer
from world_model.base import EntityKind, WorldModel


def _normalize_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


class AStarPlanner(ReasoningLayer):
    """Path-planning reasoner backed by a local A* grid.

    Parameters
    ----------
    lambda_safety:
        Weight applied to the risk term in the objective score.
    max_linear_vel:
        Maximum forward velocity (m/s).
    max_angular_vel:
        Maximum yaw rate (rad/s).
    """

    # Grid parameters
    GRID_SIZE: int = 100           # cells
    CELL_SIZE: float = 0.1         # metres per cell
    # Minkowski-sum inflation: treats each obstacle as a square of half-extent
    # HALF_EXTENT_CELLS and expands by ROBOT_RADIUS_CELLS.  This correctly
    # handles square obstacle corners (vs a pure circle which under-protects them).
    HALF_EXTENT_CELLS: float = 3.0   # typical obstacle half-extent (0.3 m / 0.1 m)
    ROBOT_RADIUS_CELLS: float = 3.0  # robot body radius + safety margin (≈0.27 m + 0.03 m)

    def __init__(
        self,
        lambda_safety: float = 1.0,
        max_linear_vel: float = 1.5,
        max_angular_vel: float = 1.2,
    ) -> None:
        self.lambda_safety = lambda_safety
        self.max_linear_vel = max_linear_vel
        self.max_angular_vel = max_angular_vel

    # ------------------------------------------------------------------
    # ReasoningLayer interface
    # ------------------------------------------------------------------

    def select_action(self, goal: Goal, world_model: WorldModel) -> Action:
        """Return the best-scored candidate action."""
        candidates = self.get_candidate_actions(goal, world_model)
        if not candidates:
            return Action(ActionType.STOP)
        return max(candidates, key=lambda a: a.score)

    def get_candidate_actions(self, goal: Goal, world_model: WorldModel) -> list[Action]:
        """Build a local occupancy grid, run A*, and propose velocity commands.

        Returns either [MOVE_FORWARD, STOP] or [STOP] depending on the plan.
        """
        robot_entity = world_model.get("robot")
        if robot_entity is None or goal.target_position is None:
            return [Action(ActionType.STOP)]

        rx, ry = robot_entity.position[0], robot_entity.position[1]
        robot_yaw: float = getattr(robot_entity, "yaw", 0.0)

        gx_w, gy_w = goal.target_position[0], goal.target_position[1]

        # Distance to goal
        dist_to_goal = math.hypot(gx_w - rx, gy_w - ry)

        # Early-exit: already at goal
        if dist_to_goal < 0.5:
            return [Action(ActionType.STOP, utility=1.0, risk=0.0)]

        # ------------------------------------------------------------------
        # Build local 100x100 occupancy grid centred on robot
        # ------------------------------------------------------------------
        grid = self._build_local_grid(rx, ry, world_model)

        # Robot is always at the centre cell
        centre = self.GRID_SIZE // 2  # 50

        # Convert goal world position to grid cell
        goal_gc = self._world_to_grid(rx, ry, gx_w, gy_w)

        # Clamp to an interior margin so that obstacle inflation from near-edge
        # obstacles cannot block the proxy goal cell.
        _m = int(self.HALF_EXTENT_CELLS + self.ROBOT_RADIUS_CELLS) + 1  # = 7
        goal_gc = (
            int(np.clip(goal_gc[0], _m, self.GRID_SIZE - 1 - _m)),
            int(np.clip(goal_gc[1], _m, self.GRID_SIZE - 1 - _m)),
        )

        # If the goal cell is still blocked, walk toward centre until free
        for _ in range(_m + 1):
            if grid[goal_gc[0], goal_gc[1]] < 0.5:
                break
            dr = 1 if centre > goal_gc[0] else (-1 if centre < goal_gc[0] else 0)
            dc = 1 if centre > goal_gc[1] else (-1 if centre < goal_gc[1] else 0)
            if dr == 0 and dc == 0:
                break
            goal_gc = (goal_gc[0] + dr, goal_gc[1] + dc)

        # ------------------------------------------------------------------
        # Run A*
        # ------------------------------------------------------------------
        start_cell = (centre, centre)
        path = astar(grid, start_cell, goal_gc)

        if not path:
            # No path: propose a turn to try to escape
            return [
                Action(
                    ActionType.MOVE_FORWARD,
                    linear_velocity=0.0,
                    angular_velocity=self.max_angular_vel,
                    utility=0.1,
                    risk=0.0,
                )
            ]

        # ------------------------------------------------------------------
        # Proximity — needed for lookahead selection and speed cap below.
        # ------------------------------------------------------------------
        all_entities = world_model.get_all()
        min_entity_dist = math.inf
        for entity in all_entities:
            if entity.entity_id == "robot":
                continue
            ex, ey = entity.position[0], entity.position[1]
            d = math.hypot(ex - rx, ey - ry)
            if d < min_entity_dist:
                min_entity_dist = d
        if math.isinf(min_entity_dist):
            min_entity_dist = 10.0

        # ------------------------------------------------------------------
        # Adaptive lookahead: long in open space so the robot starts turning
        # well before an obstacle (avoids head-on approach to obstacle faces);
        # short near obstacles for tight boundary tracking.
        #
        # 20 cells (2 m) is needed: the east segment to obstacle (2,0) is
        # ~13 cells long, so path[8] still points due east and produces
        # near-zero angular correction.  path[20] lands in the south segment
        # and gives ~28° heading error, which steers the robot SE from the
        # start rather than head-on into the obstacle corner.
        # ------------------------------------------------------------------
        if min_entity_dist > 1.5:
            lookahead_idx = min(20, len(path) - 1)
        else:
            lookahead_idx = min(3, len(path) - 1)
        next_cell = path[lookahead_idx]

        # Convert that cell back to world coordinates
        wx, wy = self._grid_to_world(rx, ry, next_cell[0], next_cell[1])

        desired_yaw = math.atan2(wy - ry, wx - rx)
        yaw_error = _normalize_angle(desired_yaw - robot_yaw)

        angular = _clamp(yaw_error * 4.0, self.max_angular_vel)
        linear = self.max_linear_vel * max(0.1, 1.0 - abs(yaw_error) / math.pi)

        # ------------------------------------------------------------------
        # Utility and risk
        # ------------------------------------------------------------------
        utility = max(0.0, 1.0 - dist_to_goal / 10.0)

        # Hard stop below 0.5 m (≈ robot_radius + obstacle_half_extent plus
        # buffer). Between 0.5 m and 0.8 m ramp speed from 0 to max_vel so
        # the robot moves at ~1 m/s at the A* routing boundary (0.6 m) without
        # physical contact risk.
        if min_entity_dist < 0.5:
            linear = 0.0
        elif min_entity_dist < 0.8:
            linear = min(linear, (min_entity_dist - 0.5) / 0.3 * self.max_linear_vel)

        # Normalize by 1.5 so UncertaintyRule (threshold 0.7) fires only at <0.45 m,
        # giving a clear margin above the A* routing boundary (INFLATE_RADIUS = 0.6 m).
        risk = max(0.0, 1.0 - min_entity_dist / 1.5) * self.lambda_safety

        move_action = Action(
            ActionType.MOVE_FORWARD,
            linear_velocity=linear,
            angular_velocity=angular,
            utility=utility,
            risk=risk,
        )
        # When A* found a path, always execute it — STOP is only offered
        # when there is no path (so the safety layer remains the sole override).
        return [move_action]

    # ------------------------------------------------------------------
    # Grid helpers
    # ------------------------------------------------------------------

    def _build_local_grid(self, rx: float, ry: float, world_model: WorldModel) -> np.ndarray:
        """Rasterise world-model entities onto the local occupancy grid."""
        grid = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=np.float32)

        for entity in world_model.get_all():
            if entity.kind in (EntityKind.ROBOT, EntityKind.TARGET):
                continue
            ex, ey = entity.position[0], entity.position[1]
            gc = self._world_to_grid(rx, ry, ex, ey)
            gr, gcc = gc  # row, col

            # Skip obstacles whose centre falls outside the grid — clamping
            # them to the border would corrupt goal cells near the edge.
            if not (0 <= gr < self.GRID_SIZE and 0 <= gcc < self.GRID_SIZE):
                continue

            # Minkowski-sum inflation: treat the obstacle as a square of half-extent
            # HALF_EXTENT_CELLS and expand by ROBOT_RADIUS_CELLS.  This correctly
            # protects corners of square obstacles, where pure circular inflation from
            # the centre underestimates the required clearance.
            max_ext = int(self.HALF_EXTENT_CELLS + self.ROBOT_RADIUS_CELLS) + 1
            r_min = max(0, gr - max_ext)
            r_max = min(self.GRID_SIZE, gr + max_ext + 1)
            c_min = max(0, gcc - max_ext)
            c_max = min(self.GRID_SIZE, gcc + max_ext + 1)
            rows = np.arange(r_min, r_max)[:, None]
            cols = np.arange(c_min, c_max)[None, :]
            dr_c = np.maximum(np.abs(rows - gr) - self.HALF_EXTENT_CELLS, 0.0)
            dc_c = np.maximum(np.abs(cols - gcc) - self.HALF_EXTENT_CELLS, 0.0)
            in_obstacle = dr_c ** 2 + dc_c ** 2 <= self.ROBOT_RADIUS_CELLS ** 2
            grid[r_min:r_max, c_min:c_max][in_obstacle] = 1.0

        # Always keep the robot's own cell traversable so A* can plan an escape
        # if the robot drifts inside an inflation zone due to physics settling.
        centre = self.GRID_SIZE // 2
        grid[centre, centre] = 0.0

        return grid

    def _world_to_grid(
        self, rx: float, ry: float, wx: float, wy: float
    ) -> tuple[int, int]:
        """Convert a world (x, y) position to a local grid (row, col)."""
        half = (self.GRID_SIZE * self.CELL_SIZE) / 2.0
        centre = self.GRID_SIZE // 2
        # col corresponds to x (east), row corresponds to y (north)
        col = int(round(centre + (wx - rx) / self.CELL_SIZE))
        row = int(round(centre + (wy - ry) / self.CELL_SIZE))
        return (row, col)

    def _grid_to_world(
        self, rx: float, ry: float, row: int, col: int
    ) -> tuple[float, float]:
        """Convert a local grid (row, col) back to world (x, y)."""
        centre = self.GRID_SIZE // 2
        wx = rx + (col - centre) * self.CELL_SIZE
        wy = ry + (row - centre) * self.CELL_SIZE
        return wx, wy
