from dataclasses import dataclass, field
import numpy as np


@dataclass
class RGBFrame:
    data: np.ndarray       # (H, W, 3) uint8
    width: int
    height: int
    timestamp: float


@dataclass
class DepthFrame:
    data: np.ndarray       # (H, W) float32, values in meters
    width: int
    height: int
    timestamp: float


@dataclass
class PositionReading:
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    timestamp: float = 0.0


@dataclass
class CollisionReading:
    in_collision: bool
    contact_body_ids: list[int] = field(default_factory=list)
    num_contacts: int = 0
    timestamp: float = 0.0


@dataclass
class SensorBundle:
    rgb: RGBFrame
    depth: DepthFrame
    position: PositionReading
    collision: CollisionReading
