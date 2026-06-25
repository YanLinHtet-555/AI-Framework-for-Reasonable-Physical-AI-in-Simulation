"""
S4Uncertainty: high-noise, high-false-negative scenario with 3 static obstacles.

NOISE_STD = 0.3, FALSE_NEG_RATE = 0.2 — read by the runner to configure the detector.

Goal position: (8.0, 0.0, 0.0)
Time limit   : 90 seconds
"""
from __future__ import annotations

import math

from scenarios.base import Scenario
from simulation.environment import SimulationEnvironment
from simulation.robot import Robot
from simulation.worlds.basic_world import BasicWorld


class S4Uncertainty(Scenario):
    """Uncertainty-stress scenario: sensor noise + false negatives."""

    name = "s4_uncertainty"
    GOAL: tuple[float, float, float] = (8.0, 0.0, 0.0)

    NOISE_STD: float = 0.3
    FALSE_NEG_RATE: float = 0.2

    _OBSTACLE_SPECS: list = [
        ([2.0,  0.5, 0.25],  [0.3, 0.3, 0.25]),
        ([4.5, -0.5, 0.25],  [0.3, 0.3, 0.25]),
        ([6.5,  0.0, 0.25],  [0.3, 0.3, 0.25]),
    ]

    # ------------------------------------------------------------------
    # Scenario interface
    # ------------------------------------------------------------------

    def setup(self, env: SimulationEnvironment) -> None:
        world = BasicWorld(obstacle_specs=self._OBSTACLE_SPECS)
        env.load_world(world)
        env.load_robot(Robot(start_pos=(0.0, 0.0, 0.15)))

    def is_complete(self, env: SimulationEnvironment) -> bool:
        return self.is_success(env) or env.elapsed_time > 90.0

    def is_success(self, env: SimulationEnvironment) -> bool:
        pos = env.robot.get_pose(env._client)[0]
        dist = math.sqrt(
            (pos[0] - self.GOAL[0]) ** 2
            + (pos[1] - self.GOAL[1]) ** 2
        )
        return dist < 0.5

    def update(self, env: SimulationEnvironment) -> None:
        """No dynamic elements."""
        pass

    # ------------------------------------------------------------------
    # Scenario noise/uncertainty properties (read by runner)
    # ------------------------------------------------------------------

    @property
    def noise_std(self) -> float:
        return self.NOISE_STD

    @property
    def false_neg_rate(self) -> float:
        return self.FALSE_NEG_RATE

    @property
    def human_ids(self) -> list[int]:
        return []
