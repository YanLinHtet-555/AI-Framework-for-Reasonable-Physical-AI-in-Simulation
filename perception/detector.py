"""
SimulatedDetector: uses PyBullet ground truth with configurable Gaussian noise
and false-negative rate to produce DetectedObject and HumanPosition lists.
"""
from __future__ import annotations

import numpy as np
import pybullet as p

from perception.base import DetectedObject, HumanPosition


class SimulatedDetector:
    """Ground-truth detector with additive Gaussian noise and false negatives.

    Parameters
    ----------
    detection_range:
        Maximum distance (metres) at which objects are detected.
    noise_std:
        Standard deviation of the Gaussian noise added to each position axis.
    false_neg_rate:
        Probability in [0, 1] that any individual detection is dropped.
    """

    def __init__(
        self,
        detection_range: float = 8.0,
        noise_std: float = 0.05,
        false_neg_rate: float = 0.0,
    ) -> None:
        self.detection_range = detection_range
        self.noise_std = noise_std
        self.false_neg_rate = false_neg_rate
        self._rng = np.random.default_rng()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        robot_id: int,
        obstacle_ids: list[int],
        human_ids: list[int],
        client_id: int,
    ) -> tuple[list[DetectedObject], list[HumanPosition]]:
        """Return detected obstacles and humans relative to the simulation state.

        For each entity within `detection_range`:
          - Apply Gaussian noise to its true position.
          - Optionally drop the detection (false negative).
          - Compute confidence based on distance (linear decay to 0 at max range).

        Obstacles produce one DetectedObject (label="obstacle").
        Humans produce both a DetectedObject (label="person") and a HumanPosition.
        """
        robot_pos, _ = p.getBasePositionAndOrientation(robot_id, physicsClientId=client_id)
        rx, ry = robot_pos[0], robot_pos[1]

        detected_objects: list[DetectedObject] = []
        detected_humans: list[HumanPosition] = []

        # --- Obstacles ---
        for i, obs_id in enumerate(obstacle_ids):
            pos, _ = p.getBasePositionAndOrientation(obs_id, physicsClientId=client_id)
            dist = float(np.hypot(pos[0] - rx, pos[1] - ry))
            if dist > self.detection_range:
                continue
            if self._rng.random() < self.false_neg_rate:
                continue

            noisy_pos = self._add_noise(pos)
            confidence = self._confidence(dist)
            detected_objects.append(
                DetectedObject(
                    object_id=f"obstacle_{obs_id}",
                    label="obstacle",
                    position=noisy_pos,
                    confidence=confidence,
                )
            )

        # --- Humans ---
        for human_id in human_ids:
            try:
                pos, _ = p.getBasePositionAndOrientation(human_id, physicsClientId=client_id)
            except Exception:
                continue
            dist = float(np.hypot(pos[0] - rx, pos[1] - ry))
            if dist > self.detection_range:
                continue
            if self._rng.random() < self.false_neg_rate:
                continue

            noisy_pos = self._add_noise(pos)
            confidence = self._confidence(dist)

            # Humans appear both as a DetectedObject and as a HumanPosition
            detected_objects.append(
                DetectedObject(
                    object_id=f"person_{human_id}",
                    label="person",
                    position=noisy_pos,
                    confidence=confidence,
                )
            )
            detected_humans.append(
                HumanPosition(
                    human_id=str(human_id),
                    position=noisy_pos,
                    velocity=(0.0, 0.0, 0.0),
                    confidence=confidence,
                )
            )

        return detected_objects, detected_humans

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _add_noise(self, pos: tuple) -> tuple[float, float, float]:
        """Apply zero-mean Gaussian noise to (x, y, z)."""
        noise = self._rng.normal(0.0, self.noise_std, size=3)
        return (
            float(pos[0]) + float(noise[0]),
            float(pos[1]) + float(noise[1]),
            float(pos[2]) + float(noise[2]),
        )

    def _confidence(self, dist: float) -> float:
        """Linear confidence: 1.0 at distance 0, 0.0 at detection_range."""
        if self.detection_range <= 0.0:
            return 1.0
        return float(np.clip(1.0 - dist / self.detection_range, 0.0, 1.0))
