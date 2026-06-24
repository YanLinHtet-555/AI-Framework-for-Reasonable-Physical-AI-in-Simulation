from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from world_model.base import WorldModel


class ActionType(Enum):
    MOVE_FORWARD = "move_forward"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    STOP = "stop"
    PICK_UP = "pick_up"
    DROP = "drop"


@dataclass
class Action:
    action_type: ActionType
    linear_velocity: float = 0.0
    angular_velocity: float = 0.0
    target_id: str | None = None
    utility: float = 0.0
    risk: float = 0.0

    @property
    def score(self) -> float:
        """Pre-computed objective value (utility - lambda * risk). Set by the reasoner."""
        return self.utility - self.risk


class GoalType(Enum):
    NAVIGATE = "navigate"
    DELIVER = "deliver"
    AVOID = "avoid"
    IDLE = "idle"


@dataclass
class Goal:
    goal_type: GoalType
    target_position: tuple[float, float, float] | None = None
    target_id: str | None = None
    description: str = ""
    completed: bool = False


class ReasoningLayer(ABC):
    """
    Generates candidate actions, scores them via the objective function,
    and returns the highest-scoring action for safety gating.
    """

    @abstractmethod
    def select_action(self, goal: Goal, world_model: WorldModel) -> Action:
        ...

    @abstractmethod
    def get_candidate_actions(self, goal: Goal, world_model: WorldModel) -> list[Action]:
        ...
