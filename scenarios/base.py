from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass

from simulation.environment import SimulationEnvironment
from metrics.collector import EpisodeMetrics


@dataclass
class ScenarioResult:
    scenario_name: str
    success: bool
    metrics: EpisodeMetrics


class Scenario(ABC):
    name: str = "base_scenario"

    @abstractmethod
    def setup(self, env: SimulationEnvironment):
        """Load world, place robot and obstacles for this scenario."""
        ...

    @abstractmethod
    def is_complete(self, env: SimulationEnvironment) -> bool:
        """Return True when the episode should end (success or failure)."""
        ...

    @abstractmethod
    def is_success(self, env: SimulationEnvironment) -> bool:
        """Return True if the task was completed successfully."""
        ...

    def update(self, env: SimulationEnvironment) -> None:
        """Called each simulation step. Override for dynamic scenarios."""
        pass

    @property
    def human_ids(self) -> list[int]:
        return []

    @property
    def noise_std(self) -> float:
        return 0.05

    @property
    def false_neg_rate(self) -> float:
        return 0.0
