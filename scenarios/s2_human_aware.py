"""
S2HumanAware: navigate to goal while two pedestrians cross the path.

Goal position: (8.0, 0.0, 0.0)
Time limit   : 90 seconds
Success      : reach within 0.5 m of goal
"""
from __future__ import annotations

import math

from scenarios.base import Scenario
from simulation.environment import SimulationEnvironment
from simulation.human import SimulatedHuman
from simulation.robot import Robot
from simulation.worlds.basic_world import BasicWorld


class S2HumanAware(Scenario):
    """Human-aware navigation scenario with two crossing pedestrians."""

    name = "s2_human_aware"
    GOAL: tuple[float, float, float] = (8.0, 0.0, 0.0)

    def __init__(self) -> None:
        # Two humans with crossing waypoints
        self._humans: list[SimulatedHuman] = [
            SimulatedHuman(
                waypoints=[
                    [4.0,  2.0, 0.3],
                    [4.0, -2.0, 0.3],
                    [4.0,  2.0, 0.3],
                ],
                speed=0.5,
            ),
            SimulatedHuman(
                waypoints=[
                    [6.0, -2.0, 0.3],
                    [6.0,  2.0, 0.3],
                    [6.0, -2.0, 0.3],
                ],
                speed=0.5,
            ),
        ]
        self._human_ids: list[int] = []

    # ------------------------------------------------------------------
    # Scenario interface
    # ------------------------------------------------------------------

    def setup(self, env: SimulationEnvironment) -> None:
        """Load an empty world, place the robot and spawn humans."""
        world = BasicWorld(obstacle_specs=[])
        env.load_world(world)
        env.load_robot(Robot(start_pos=(0.0, 0.0, 0.15)))

        self._human_ids = []
        for human in self._humans:
            hid = human.load(env._client)
            self._human_ids.append(hid)

    def update(self, env: SimulationEnvironment) -> None:
        """Move all humans one step forward."""
        dt = env.config.time_step * 10
        for human in self._humans:
            human.update(dt, env._client)

    def is_complete(self, env: SimulationEnvironment) -> bool:
        return self.is_success(env) or env.elapsed_time > 90.0

    def is_success(self, env: SimulationEnvironment) -> bool:
        pos = env.robot.get_pose(env._client)[0]
        dist = math.sqrt(
            (pos[0] - self.GOAL[0]) ** 2
            + (pos[1] - self.GOAL[1]) ** 2
        )
        return dist < 0.5

    @property
    def human_ids(self) -> list[int]:
        return list(self._human_ids)
