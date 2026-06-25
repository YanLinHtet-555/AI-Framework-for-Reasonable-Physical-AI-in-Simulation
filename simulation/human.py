"""
SimulatedHuman: a kinematic pedestrian that follows a sequence of waypoints.

The human is visualised as a blue sphere (radius 0.3 m, mass 0).
Position is updated each step via resetBasePositionAndOrientation +
resetBaseVelocity so that the physics engine sees a kinematic body.
"""
from __future__ import annotations

import math

import pybullet as p


class SimulatedHuman:
    """Kinematic pedestrian that walks between a list of waypoints.

    Parameters
    ----------
    waypoints:
        List of [x, y, z] positions the human will visit in order.
        After the last waypoint the human stops (or you can extend the list).
    speed:
        Walking speed in metres per second.
    """

    RADIUS: float = 0.3

    def __init__(self, waypoints: list[list[float]], speed: float = 0.5) -> None:
        self.waypoints = [list(wp) for wp in waypoints]
        self.speed = speed
        self._body_id: int = -1
        self._current_wp: int = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self, client_id: int) -> int:
        """Create the human sphere in PyBullet and return its body ID."""
        start_pos = self.waypoints[0] if self.waypoints else [0.0, 0.0, self.RADIUS]

        col_id = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=self.RADIUS,
            physicsClientId=client_id,
        )
        vis_id = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=self.RADIUS,
            rgbaColor=[0.1, 0.3, 0.9, 1.0],  # blue
            physicsClientId=client_id,
        )
        self._body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=start_pos,
            physicsClientId=client_id,
        )
        return self._body_id

    # ------------------------------------------------------------------
    # Per-step update
    # ------------------------------------------------------------------

    def update(self, dt: float, client_id: int) -> None:
        """Move the human toward its current waypoint by `speed * dt` metres."""
        if self._body_id < 0 or self._current_wp >= len(self.waypoints):
            return

        pos, orn = p.getBasePositionAndOrientation(self._body_id, physicsClientId=client_id)
        target = self.waypoints[self._current_wp]

        dx = target[0] - pos[0]
        dy = target[1] - pos[1]
        dz = target[2] - pos[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        if dist < 0.15:
            # Advance to next waypoint
            self._current_wp += 1
            if self._current_wp >= len(self.waypoints):
                # Reached last waypoint – stop
                p.resetBaseVelocity(
                    self._body_id,
                    linearVelocity=[0.0, 0.0, 0.0],
                    angularVelocity=[0.0, 0.0, 0.0],
                    physicsClientId=client_id,
                )
                return
            target = self.waypoints[self._current_wp]
            dx = target[0] - pos[0]
            dy = target[1] - pos[1]
            dz = target[2] - pos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        if dist < 1e-6:
            return

        # Step distance this dt
        step = min(self.speed * dt, dist)
        scale = step / dist
        new_pos = [pos[0] + dx * scale, pos[1] + dy * scale, pos[2] + dz * scale]

        # Linear velocity for physics visualisation
        if dt > 0:
            vx = dx / dist * self.speed
            vy = dy / dist * self.speed
            vz = dz / dist * self.speed
        else:
            vx = vy = vz = 0.0

        p.resetBasePositionAndOrientation(
            self._body_id,
            new_pos,
            orn,
            physicsClientId=client_id,
        )
        p.resetBaseVelocity(
            self._body_id,
            linearVelocity=[vx, vy, vz],
            angularVelocity=[0.0, 0.0, 0.0],
            physicsClientId=client_id,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def body_id(self) -> int:
        return self._body_id
