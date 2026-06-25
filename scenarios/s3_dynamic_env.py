"""
S3DynamicEnv: navigate to goal with 2 static obstacles and 1 oscillating obstacle.

Goal position: (8.0, 0.0, 0.0)
Time limit   : 90 seconds
The dynamic obstacle oscillates at x=4, y=1.5*sin(t*0.8).
"""
from __future__ import annotations

import math

import pybullet as p

from scenarios.base import Scenario
from simulation.environment import SimulationEnvironment
from simulation.robot import Robot
from simulation.worlds.basic_world import BasicWorld


class S3DynamicEnv(Scenario):
    """Dynamic environment with one oscillating obstacle."""

    name = "s3_dynamic_env"
    GOAL: tuple[float, float, float] = (8.0, 0.0, 0.0)

    _STATIC_SPECS: list = [
        ([2.0,  0.5, 0.25], [0.3, 0.3, 0.25]),
        ([6.0, -0.5, 0.25], [0.3, 0.3, 0.25]),
    ]

    def __init__(self) -> None:
        self._dynamic_id: int = -1

    # ------------------------------------------------------------------
    # Scenario interface
    # ------------------------------------------------------------------

    def setup(self, env: SimulationEnvironment) -> None:
        """Load world with static obstacles, add dynamic oscillating box."""
        world = BasicWorld(obstacle_specs=self._STATIC_SPECS)
        env.load_world(world)
        env.load_robot(Robot(start_pos=(0.0, 0.0, 0.15)))

        # Create the dynamic (kinematic) obstacle
        col_id = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[0.3, 0.3, 0.25],
            physicsClientId=env._client,
        )
        vis_id = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.3, 0.3, 0.25],
            rgbaColor=[0.2, 0.8, 0.2, 1.0],  # green to distinguish
            physicsClientId=env._client,
        )
        self._dynamic_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=[4.0, 0.0, 0.25],
            physicsClientId=env._client,
        )

        # Register with the world so the perception layer sees it
        env.world.obstacle_ids.append(self._dynamic_id)

    def update(self, env: SimulationEnvironment) -> None:
        """Animate the oscillating obstacle."""
        if self._dynamic_id < 0:
            return
        t = env.elapsed_time
        y = 1.5 * math.sin(t * 0.8)
        p.resetBasePositionAndOrientation(
            self._dynamic_id,
            [4.0, y, 0.25],
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=env._client,
        )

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
        return []
