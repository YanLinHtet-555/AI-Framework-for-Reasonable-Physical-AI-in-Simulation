"""
SimulationPerceptionLayer: integrates SimulatedDetector and depth_to_occupancy_grid
to produce a full PerceptionState from a SensorBundle.
"""
from __future__ import annotations

from perception.base import PerceptionLayer, PerceptionState
from perception.detector import SimulatedDetector
from perception.occupancy_grid import depth_to_occupancy_grid
from simulation.sensors import SensorBundle


class SimulationPerceptionLayer(PerceptionLayer):
    """Full perception pipeline for the simulation.

    Parameters
    ----------
    robot_id:
        PyBullet body ID of the robot.
    obstacle_ids:
        PyBullet body IDs of static/dynamic obstacles.
    human_ids:
        PyBullet body IDs of simulated humans.  This list is intentionally
        mutable so the scenario runner can update it between steps as humans
        are added or removed.
    client_id:
        PyBullet physics client ID.
    noise_std:
        Gaussian noise standard deviation passed to SimulatedDetector.
    false_neg_rate:
        False-negative rate passed to SimulatedDetector.
    """

    def __init__(
        self,
        robot_id: int,
        obstacle_ids: list[int],
        human_ids: list[int],
        client_id: int,
        noise_std: float = 0.05,
        false_neg_rate: float = 0.0,
    ) -> None:
        self.robot_id = robot_id
        self.obstacle_ids = obstacle_ids
        self.human_ids: list[int] = list(human_ids)  # mutable – runner updates this
        self.client_id = client_id

        self._detector = SimulatedDetector(
            detection_range=8.0,
            noise_std=noise_std,
            false_neg_rate=false_neg_rate,
        )

    # ------------------------------------------------------------------
    # PerceptionLayer interface
    # ------------------------------------------------------------------

    def process(self, bundle: SensorBundle) -> PerceptionState:
        """Convert a SensorBundle into a structured PerceptionState.

        Steps:
        1. Run SimulatedDetector to get objects and human positions.
        2. Run depth_to_occupancy_grid to build a local obstacle map.
        3. Package everything into a PerceptionState.
        """
        pos = bundle.position
        robot_position = (pos.x, pos.y, pos.z)
        robot_yaw = pos.yaw

        # Ground-truth detection with noise
        detected_objects, detected_humans = self._detector.detect(
            robot_id=self.robot_id,
            obstacle_ids=self.obstacle_ids,
            human_ids=self.human_ids,
            client_id=self.client_id,
        )

        # Build occupancy grid from depth image
        obstacle_map = depth_to_occupancy_grid(
            depth_data=bundle.depth.data,
            robot_yaw=robot_yaw,
            robot_position=robot_position,
        )

        return PerceptionState(
            objects=detected_objects,
            humans=detected_humans,
            obstacle_map=obstacle_map,
            robot_position=robot_position,
            robot_yaw=robot_yaw,
            timestamp=pos.timestamp,
        )
