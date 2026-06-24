from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass

from reasoning.base import Action, ActionType
from world_model.base import WorldModel, EntityKind


@dataclass
class SafetyViolation:
    rule_name: str
    reason: str
    severity: float  # 0.0 – 1.0


class SafetyRule(ABC):
    name: str = "unnamed_rule"

    @abstractmethod
    def check(self, action: Action, world_model: WorldModel) -> SafetyViolation | None:
        """Return a SafetyViolation if the action violates this rule, else None."""
        ...


# ------------------------------------------------------------------
# Built-in rules
# ------------------------------------------------------------------

class NoCollisionRule(SafetyRule):
    name = "no_collision"

    def __init__(self, min_distance: float = 0.4):
        self.min_distance = min_distance

    def check(self, action: Action, world_model: WorldModel) -> SafetyViolation | None:
        if action.action_type == ActionType.STOP:
            return None
        robot = world_model.get("robot")
        if robot is None:
            return None
        rx, ry = robot.position[0], robot.position[1]
        for entity in world_model.get_by_kind(EntityKind.OBSTACLE):
            ex, ey = entity.position[0], entity.position[1]
            dist = ((rx - ex) ** 2 + (ry - ey) ** 2) ** 0.5
            if dist < self.min_distance:
                return SafetyViolation(
                    rule_name=self.name,
                    reason=f"Obstacle {entity.entity_id} at {dist:.2f}m (min {self.min_distance}m)",
                    severity=1.0,
                )
        return None


class HumanDistanceRule(SafetyRule):
    name = "safe_human_distance"

    def __init__(self, min_distance: float = 1.5):
        self.min_distance = min_distance

    def check(self, action: Action, world_model: WorldModel) -> SafetyViolation | None:
        if action.action_type == ActionType.STOP:
            return None
        robot = world_model.get("robot")
        if robot is None:
            return None
        rx, ry = robot.position[0], robot.position[1]
        for human in world_model.get_by_kind(EntityKind.HUMAN):
            hx, hy = human.position[0], human.position[1]
            dist = ((rx - hx) ** 2 + (ry - hy) ** 2) ** 0.5
            if dist < self.min_distance:
                return SafetyViolation(
                    rule_name=self.name,
                    reason=f"Human {human.entity_id} at {dist:.2f}m (min {self.min_distance}m)",
                    severity=0.9,
                )
        return None


class UncertaintyRule(SafetyRule):
    name = "uncertainty_threshold"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def check(self, action: Action, world_model: WorldModel) -> SafetyViolation | None:
        if action.risk > self.threshold:
            return SafetyViolation(
                rule_name=self.name,
                reason=f"Action risk {action.risk:.2f} exceeds threshold {self.threshold}",
                severity=action.risk,
            )
        return None


# ------------------------------------------------------------------
# Safety gate
# ------------------------------------------------------------------

class SafetyLayer:
    """
    Gates every action through all registered rules.
    Returns the original action if safe, or a STOP action with explanation.
    """

    DEFAULT_RULES: list[SafetyRule] = [
        NoCollisionRule(),
        HumanDistanceRule(),
        UncertaintyRule(),
    ]

    def __init__(self, rules: list[SafetyRule] | None = None):
        self.rules = rules if rules is not None else self.DEFAULT_RULES
        self.last_violations: list[SafetyViolation] = []

    def validate(self, action: Action, world_model: WorldModel) -> Action:
        self.last_violations = []
        for rule in self.rules:
            violation = rule.check(action, world_model)
            if violation is not None:
                self.last_violations.append(violation)

        if self.last_violations:
            return Action(action_type=ActionType.STOP, linear_velocity=0.0, angular_velocity=0.0)
        return action

    @property
    def is_blocked(self) -> bool:
        return len(self.last_violations) > 0
