"""
S1StaticObstacles: navigate through a corridor of 4 static boxes.

Goal position: (8.0, 0.0, 0.0)
Time limit   : 60 seconds
Success      : reach within 0.5 m of goal
"""
from __future__ import annotations

import math

from scenarios.base import Scenario
from simulation.environment import SimulationEnvironment
from simulation.robot import Robot
from simulation.worlds.basic_world import BasicWorld


class S1StaticObstacles(Scenario):
    """Static-obstacle corridor scenario."""

    name = "s1_static_obstacles"
    GOAL: tuple[float, float, float] = (8.0, 0.0, 0.0)

    # 4 boxes forming a corridor: (position, half_extents)
    _OBSTACLE_SPECS: list = [
        ([2.0, 0.0, 0.25],  [0.3, 0.3, 0.25]),
        ([4.0, 1.0, 0.25],  [0.3, 0.3, 0.25]),
        ([4.0, -1.0, 0.25], [0.3, 0.3, 0.25]),
        ([6.0, 0.0, 0.25],  [0.3, 0.3, 0.25]),
    ]

    # ------------------------------------------------------------------
    # Scenario interface
    # ------------------------------------------------------------------

    def setup(self, env: SimulationEnvironment) -> None:
        """Load the world and place the robot."""
        world = BasicWorld(obstacle_specs=self._OBSTACLE_SPECS)
        env.load_world(world)
        env.load_robot(Robot(start_pos=(0.0, 0.0, 0.15)))

    def is_complete(self, env: SimulationEnvironment) -> bool:
        return self.is_success(env) or env.elapsed_time > 60.0

    def is_success(self, env: SimulationEnvironment) -> bool:
        pos = env.robot.get_pose(env._client)[0]
        dist = math.sqrt(
            (pos[0] - self.GOAL[0]) ** 2
            + (pos[1] - self.GOAL[1]) ** 2
            + (pos[2] - self.GOAL[2]) ** 2
        )
        return dist < 0.5

    def update(self, env: SimulationEnvironment) -> None:
        """No dynamic elements in this scenario."""
        pass

    @property
    def human_ids(self) -> list[int]:
        return []
