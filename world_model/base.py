from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum

from perception.base import PerceptionState


class EntityKind(Enum):
    OBSTACLE = "obstacle"
    HUMAN = "human"
    TARGET = "target"
    ROBOT = "robot"
    UNKNOWN = "unknown"


@dataclass
class EntityState:
    entity_id: str
    kind: EntityKind
    position: tuple[float, float, float]
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    is_dynamic: bool = False
    last_seen: float = 0.0
    yaw: float = 0.0


class WorldModel:
    """
    Maintains a persistent map of all known entities.
    Updated each step from PerceptionState; old entries are retained until evicted.
    """

    EVICTION_TIMEOUT: float = 5.0  # seconds without observation

    def __init__(self):
        self._entities: dict[str, EntityState] = {}

    def update(self, perception: PerceptionState):
        now = perception.timestamp

        # Update obstacles from detected objects
        for obj in perception.objects:
            kind = EntityKind.HUMAN if obj.label == "person" else EntityKind.OBSTACLE
            eid = obj.object_id
            if eid in self._entities:
                prev = self._entities[eid]
                dt = now - prev.last_seen
                vel = self._estimate_velocity(prev.position, obj.position, dt)
                self._entities[eid] = EntityState(
                    entity_id=eid,
                    kind=kind,
                    position=obj.position,
                    velocity=vel,
                    is_dynamic=any(abs(v) > 0.05 for v in vel),
                    last_seen=now,
                )
            else:
                self._entities[eid] = EntityState(
                    entity_id=eid,
                    kind=kind,
                    position=obj.position,
                    last_seen=now,
                )

        # Update human positions
        for human in perception.humans:
            eid = f"human_{human.human_id}"
            self._entities[eid] = EntityState(
                entity_id=eid,
                kind=EntityKind.HUMAN,
                position=human.position,
                velocity=human.velocity,
                is_dynamic=True,
                last_seen=now,
            )

        # Update robot own position
        self._entities["robot"] = EntityState(
            entity_id="robot",
            kind=EntityKind.ROBOT,
            position=perception.robot_position,
            last_seen=now,
            yaw=perception.robot_yaw,
        )

        # Evict stale entities
        stale = [eid for eid, e in self._entities.items() if now - e.last_seen > self.EVICTION_TIMEOUT]
        for eid in stale:
            del self._entities[eid]

    def get_all(self) -> list[EntityState]:
        return list(self._entities.values())

    def get_by_kind(self, kind: EntityKind) -> list[EntityState]:
        return [e for e in self._entities.values() if e.kind == kind]

    def get(self, entity_id: str) -> EntityState | None:
        return self._entities.get(entity_id)

    @staticmethod
    def _estimate_velocity(
        prev_pos: tuple[float, float, float],
        curr_pos: tuple[float, float, float],
        dt: float,
    ) -> tuple[float, float, float]:
        if dt <= 0:
            return (0.0, 0.0, 0.0)
        return (
            (curr_pos[0] - prev_pos[0]) / dt,
            (curr_pos[1] - prev_pos[1]) / dt,
            (curr_pos[2] - prev_pos[2]) / dt,
        )
