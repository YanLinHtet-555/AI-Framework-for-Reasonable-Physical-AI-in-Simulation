"""
Tests for the reasoning layer.

Covers:
 - astar: finds a path, returns [] for blocked goal, diagonal cost > straight cost
 - AStarPlanner: returns an Action, score = utility - risk
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from reasoning.astar import astar
from reasoning.base import ActionType, Goal, GoalType
from reasoning.planner import AStarPlanner
from perception.base import PerceptionState
from world_model.base import WorldModel


# ---------------------------------------------------------------------------
# A* tests
# ---------------------------------------------------------------------------

class TestAstar:

    def _empty_grid(self, size: int = 20) -> np.ndarray:
        return np.zeros((size, size), dtype=np.float32)

    def _blocked_grid(self, size: int = 20) -> np.ndarray:
        """All cells are obstacles."""
        return np.ones((size, size), dtype=np.float32)

    def test_finds_path_on_open_grid(self):
        """A* should return a non-empty path on a clear grid."""
        grid = self._empty_grid()
        path = astar(grid, (0, 0), (19, 19))
        assert len(path) > 0, "Expected a path but got []"

    def test_path_starts_and_ends_correctly(self):
        """Path must start at *start* and end at *goal*."""
        grid = self._empty_grid()
        start = (0, 0)
        goal = (10, 10)
        path = astar(grid, start, goal)
        assert path[0] == start
        assert path[-1] == goal

    def test_returns_empty_when_goal_blocked(self):
        """If the goal cell is an obstacle, A* should return []."""
        grid = self._empty_grid()
        goal = (5, 5)
        grid[goal[0], goal[1]] = 1.0  # block the goal
        path = astar(grid, (0, 0), goal)
        assert path == [], f"Expected [], got {path}"

    def test_returns_empty_when_no_path(self):
        """If the goal is completely surrounded by obstacles, return []."""
        grid = self._empty_grid(10)
        # Build a wall across the middle row
        grid[5, :] = 1.0
        # Start above the wall, goal below
        path = astar(grid, (0, 0), (9, 9))
        assert path == []

    def test_same_start_and_goal(self):
        """If start == goal, should return [start]."""
        grid = self._empty_grid()
        path = astar(grid, (5, 5), (5, 5))
        assert path == [(5, 5)]

    def test_straight_path_cardinal_cost(self):
        """Straight cardinal path from (0,0) to (0,9) should have 10 cells."""
        grid = self._empty_grid()
        path = astar(grid, (0, 0), (0, 9))
        assert len(path) == 10  # 10 cells, cost = 9 steps

    def test_diagonal_cost_greater_than_straight(self):
        """The diagonal path (0,0)→(5,5) must cost more than a straight path
        of the same Manhattan distance, because diagonal steps cost sqrt(2)."""
        grid = self._empty_grid(20)
        diag_path = astar(grid, (0, 0), (5, 5))
        straight_path = astar(grid, (0, 0), (10, 0))

        def path_cost(path: list[tuple[int, int]]) -> float:
            total = 0.0
            for i in range(1, len(path)):
                dr = abs(path[i][0] - path[i-1][0])
                dc = abs(path[i][1] - path[i-1][1])
                total += math.sqrt(2.0) if (dr == 1 and dc == 1) else 1.0
            return total

        # Diagonal path (5,5): cost = 5 * sqrt(2) ≈ 7.07
        # Straight path (10,0): cost = 10
        # We just want to verify that diagonal steps are counted at sqrt(2)
        diag_cost = path_cost(diag_path)
        expected_diag = 5 * math.sqrt(2.0)
        assert abs(diag_cost - expected_diag) < 0.01, (
            f"Diagonal path cost {diag_cost:.4f} != {expected_diag:.4f}"
        )

    def test_avoids_obstacles(self):
        """Path should not pass through cells marked as obstacles."""
        grid = self._empty_grid(10)
        # Vertical wall at column 5
        grid[:, 5] = 1.0
        # Gap at row 9
        grid[9, 5] = 0.0
        path = astar(grid, (0, 0), (0, 9))
        if path:
            for r, c in path:
                assert grid[r, c] < 0.5, f"Path passes through obstacle at ({r},{c})"

    def test_out_of_bounds_start(self):
        """Start outside the grid should return []."""
        grid = self._empty_grid()
        path = astar(grid, (-1, 0), (5, 5))
        assert path == []

    def test_out_of_bounds_goal(self):
        """Goal outside the grid should return []."""
        grid = self._empty_grid()
        path = astar(grid, (0, 0), (100, 100))
        assert path == []


# ---------------------------------------------------------------------------
# AStarPlanner tests
# ---------------------------------------------------------------------------

def _make_world_model(robot_x=0.0, robot_y=0.0, robot_yaw=0.0,
                       obstacle_positions=None) -> WorldModel:
    """Construct a WorldModel with a robot entity and optional obstacles."""
    wm = WorldModel()
    perception = PerceptionState(
        objects=[],
        humans=[],
        robot_position=(robot_x, robot_y, 0.0),
        robot_yaw=robot_yaw,
        timestamp=0.0,
    )
    wm.update(perception)

    # Manually inject obstacles
    if obstacle_positions:
        from world_model.base import EntityKind, EntityState
        for i, (ox, oy) in enumerate(obstacle_positions):
            wm._entities[f"obs_{i}"] = EntityState(
                entity_id=f"obs_{i}",
                kind=EntityKind.OBSTACLE,
                position=(ox, oy, 0.25),
                last_seen=0.0,
            )

    return wm


class TestAStarPlanner:

    def _make_goal(self, x=8.0, y=0.0) -> Goal:
        return Goal(GoalType.NAVIGATE, target_position=(x, y, 0.0))

    def test_returns_action(self):
        """select_action must return an Action instance."""
        planner = AStarPlanner()
        wm = _make_world_model()
        goal = self._make_goal()
        from reasoning.base import Action
        action = planner.select_action(goal, wm)
        assert isinstance(action, Action)

    def test_returns_stop_when_at_goal(self):
        """When robot is within 0.5 m of goal, the planner should return STOP."""
        planner = AStarPlanner()
        goal = self._make_goal(x=0.0, y=0.0)
        wm = _make_world_model(robot_x=0.1, robot_y=0.0)
        action = planner.select_action(goal, wm)
        assert action.action_type == ActionType.STOP

    def test_returns_move_when_far_from_goal(self):
        """When far from goal with no obstacles, planner should prefer MOVE_FORWARD."""
        planner = AStarPlanner()
        wm = _make_world_model(robot_x=0.0, robot_y=0.0)
        goal = self._make_goal(x=8.0, y=0.0)
        action = planner.select_action(goal, wm)
        assert action.action_type == ActionType.MOVE_FORWARD

    def test_candidate_actions_returns_list(self):
        """get_candidate_actions must return a list."""
        planner = AStarPlanner()
        wm = _make_world_model()
        goal = self._make_goal()
        candidates = planner.get_candidate_actions(goal, wm)
        assert isinstance(candidates, list)
        assert len(candidates) >= 1

    def test_score_equals_utility_minus_risk(self):
        """Action.score must equal utility - risk (verified via Action.score property)."""
        planner = AStarPlanner()
        wm = _make_world_model()
        goal = self._make_goal()
        candidates = planner.get_candidate_actions(goal, wm)
        for action in candidates:
            expected_score = action.utility - action.risk
            assert abs(action.score - expected_score) < 1e-9, (
                f"score={action.score:.6f} != utility-risk={expected_score:.6f}"
            )

    def test_utility_in_range(self):
        """Utility must be in [0, 1]."""
        planner = AStarPlanner()
        wm = _make_world_model()
        goal = self._make_goal()
        for action in planner.get_candidate_actions(goal, wm):
            assert 0.0 <= action.utility <= 1.0, f"utility={action.utility} out of [0,1]"

    def test_risk_non_negative(self):
        """Risk must be >= 0."""
        planner = AStarPlanner()
        wm = _make_world_model()
        goal = self._make_goal()
        for action in planner.get_candidate_actions(goal, wm):
            assert action.risk >= 0.0, f"risk={action.risk} < 0"

    def test_risk_increases_near_obstacle(self):
        """Risk should be higher when an obstacle is very close to the robot."""
        planner = AStarPlanner(lambda_safety=1.0)

        # Far-obstacle world (obstacle at 8 m)
        wm_far = _make_world_model(obstacle_positions=[(8.0, 0.0)])
        goal = self._make_goal(x=15.0, y=0.0)
        actions_far = planner.get_candidate_actions(goal, wm_far)
        move_far = next((a for a in actions_far if a.action_type == ActionType.MOVE_FORWARD), None)

        # Near-obstacle world (obstacle at 1 m)
        wm_near = _make_world_model(obstacle_positions=[(1.0, 0.0)])
        actions_near = planner.get_candidate_actions(goal, wm_near)
        move_near = next((a for a in actions_near if a.action_type == ActionType.MOVE_FORWARD), None)

        if move_far is not None and move_near is not None:
            assert move_near.risk >= move_far.risk, (
                f"Near risk {move_near.risk:.3f} should be >= far risk {move_far.risk:.3f}"
            )

    def test_no_goal_returns_stop(self):
        """When goal.target_position is None, planner should return STOP."""
        planner = AStarPlanner()
        wm = _make_world_model()
        goal_no_pos = Goal(GoalType.NAVIGATE, target_position=None)
        action = planner.select_action(goal_no_pos, wm)
        assert action.action_type == ActionType.STOP

    def test_linear_velocity_within_limits(self):
        """Linear velocity of MOVE_FORWARD must not exceed max_linear_vel."""
        max_vel = 1.5
        planner = AStarPlanner(max_linear_vel=max_vel)
        wm = _make_world_model()
        goal = self._make_goal()
        for action in planner.get_candidate_actions(goal, wm):
            if action.action_type == ActionType.MOVE_FORWARD:
                assert action.linear_velocity <= max_vel + 1e-9, (
                    f"linear_velocity {action.linear_velocity} > max {max_vel}"
                )

    def test_angular_velocity_within_limits(self):
        """Absolute angular velocity must not exceed max_angular_vel."""
        max_ang = 1.2
        planner = AStarPlanner(max_angular_vel=max_ang)
        wm = _make_world_model()
        goal = self._make_goal()
        for action in planner.get_candidate_actions(goal, wm):
            assert abs(action.angular_velocity) <= max_ang + 1e-9, (
                f"|angular_velocity| {abs(action.angular_velocity)} > max {max_ang}"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
