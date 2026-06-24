from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np

from simulation.sensors import SensorBundle


@dataclass
class DetectedObject:
    object_id: str
    label: str
    position: tuple[float, float, float]
    confidence: float
    bounding_box: tuple[int, int, int, int] | None = None  # (x, y, w, h) in pixels


@dataclass
class HumanPosition:
    human_id: str
    position: tuple[float, float, float]
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    confidence: float = 1.0


@dataclass
class PerceptionState:
    objects: list[DetectedObject] = field(default_factory=list)
    humans: list[HumanPosition] = field(default_factory=list)
    obstacle_map: np.ndarray = field(default_factory=lambda: np.zeros((100, 100), dtype=np.float32))
    robot_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    robot_yaw: float = 0.0
    timestamp: float = 0.0


class PerceptionLayer(ABC):
    """Converts raw SensorBundle into a structured PerceptionState."""

    @abstractmethod
    def process(self, sensor_bundle: SensorBundle) -> PerceptionState:
        ...
