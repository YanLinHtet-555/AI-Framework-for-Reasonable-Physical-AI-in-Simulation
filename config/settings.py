from dataclasses import dataclass, field
import yaml
import os


@dataclass
class SimConfig:
    time_step: float = 1.0 / 240.0
    camera_width: int = 320
    camera_height: int = 240
    camera_fov: float = 60.0
    camera_near: float = 0.1
    camera_far: float = 100.0
    gravity: float = -9.81


@dataclass
class AgentConfig:
    max_linear_velocity: float = 2.0
    max_angular_velocity: float = 1.0
    safety_distance_human: float = 1.5
    safety_distance_obstacle: float = 0.4
    uncertainty_threshold: float = 0.7
    lambda_safety: float = 1.0


@dataclass
class AppConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    gui: bool = True
    max_steps: int = 500
    log_dir: str = "logs"


def load_config(path: str | None = None) -> AppConfig:
    if path is None or not os.path.exists(path):
        return AppConfig()
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = AppConfig()
    if "sim" in raw:
        cfg.sim = SimConfig(**raw["sim"])
    if "agent" in raw:
        cfg.agent = AgentConfig(**raw["agent"])
    cfg.gui = raw.get("gui", cfg.gui)
    cfg.max_steps = raw.get("max_steps", cfg.max_steps)
    cfg.log_dir = raw.get("log_dir", cfg.log_dir)
    return cfg
