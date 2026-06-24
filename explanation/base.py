from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from reasoning.base import Action, Goal
from safety.base import SafetyViolation


@dataclass
class DecisionRecord:
    step: int
    goal: Goal
    candidates: list[Action]
    chosen: Action
    safety_violations: list[SafetyViolation]
    final_action: Action
    timestamp: float
    explanation: str = ""


class ExplanationLayer(ABC):
    @abstractmethod
    def explain(self, record: DecisionRecord) -> str:
        ...


class TemplateExplainer(ExplanationLayer):
    """Generates concise natural-language explanations from a DecisionRecord."""

    def explain(self, record: DecisionRecord) -> str:
        action_name = record.final_action.action_type.value.replace("_", " ")

        if record.safety_violations:
            reasons = "; ".join(v.reason for v in record.safety_violations)
            return (
                f"[Step {record.step}] Planned '{record.chosen.action_type.value}' "
                f"but STOPPED — safety violations: {reasons}."
            )

        if not record.candidates:
            return f"[Step {record.step}] Executed '{action_name}' (no alternatives evaluated)."

        sorted_candidates = sorted(record.candidates, key=lambda a: a.score, reverse=True)
        best = sorted_candidates[0]
        rejected = [a for a in sorted_candidates[1:] if a.score < best.score]

        parts = [
            f"[Step {record.step}] Selected '{action_name}' "
            f"(utility={best.utility:.2f}, risk={best.risk:.2f}, score={best.score:.2f})."
        ]
        if rejected:
            rej_names = ", ".join(f"'{a.action_type.value}'" for a in rejected[:2])
            parts.append(f"Rejected {rej_names} due to lower score.")

        return " ".join(parts)
