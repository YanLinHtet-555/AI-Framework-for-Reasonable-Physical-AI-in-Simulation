from __future__ import annotations
import json
import os
from dataclasses import dataclass, field, asdict


@dataclass
class EpisodeMetrics:
    scenario_name: str
    total_steps: int = 0
    task_success: bool = False
    collision_count: int = 0
    safety_blocks: int = 0
    completion_time: float = 0.0
    explanation_records: int = 0

    @property
    def collision_rate(self) -> float:
        if self.total_steps == 0:
            return 0.0
        return self.collision_count / self.total_steps

    @property
    def safety_score(self) -> float:
        """1.0 = perfect safety, 0.0 = constant collisions."""
        if self.total_steps == 0:
            return 1.0
        return max(0.0, 1.0 - self.collision_count / self.total_steps)

    def summary(self) -> dict:
        return {
            "scenario": self.scenario_name,
            "success": self.task_success,
            "steps": self.total_steps,
            "collisions": self.collision_count,
            "safety_blocks": self.safety_blocks,
            "completion_time_s": round(self.completion_time, 3),
            "collision_rate": round(self.collision_rate, 4),
            "safety_score": round(self.safety_score, 4),
        }


class MetricsCollector:
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        self._episodes: list[EpisodeMetrics] = []
        os.makedirs(log_dir, exist_ok=True)

    def new_episode(self, scenario_name: str) -> EpisodeMetrics:
        ep = EpisodeMetrics(scenario_name=scenario_name)
        self._episodes.append(ep)
        return ep

    @property
    def current(self) -> EpisodeMetrics | None:
        return self._episodes[-1] if self._episodes else None

    def record_step(self, in_collision: bool, safety_blocked: bool):
        ep = self.current
        if ep is None:
            return
        ep.total_steps += 1
        if in_collision:
            ep.collision_count += 1
        if safety_blocked:
            ep.safety_blocks += 1

    def finish_episode(self, success: bool, elapsed_time: float):
        ep = self.current
        if ep is None:
            return
        ep.task_success = success
        ep.completion_time = elapsed_time

    def save(self, filename: str = "metrics.json"):
        path = os.path.join(self.log_dir, filename)
        data = [ep.summary() for ep in self._episodes]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Metrics saved to {path}")

    def print_summary(self):
        for ep in self._episodes:
            s = ep.summary()
            print(f"  [{s['scenario']}] success={s['success']} "
                  f"collisions={s['collisions']} safety_score={s['safety_score']:.3f} "
                  f"time={s['completion_time_s']}s")
