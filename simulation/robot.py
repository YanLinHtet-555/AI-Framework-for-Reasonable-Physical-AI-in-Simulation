import pybullet as p
import pybullet_data
import numpy as np


class Robot:
    """
    Wraps a PyBullet-loaded URDF robot.
    Uses R2D2 as the default model; joints with JOINT_REVOLUTE are treated as drive wheels.
    """

    def __init__(self, urdf: str = "r2d2.urdf", start_pos=(0, 0, 0.15), start_orn=(0, 0, 0, 1)):
        self.urdf = urdf
        self.start_pos = start_pos
        self.start_orn = start_orn
        self.body_id: int = -1
        self._wheel_joints: list[int] = []

    def load(self, client_id: int) -> int:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
        self.body_id = p.loadURDF(
            self.urdf,
            self.start_pos,
            self.start_orn,
            physicsClientId=client_id,
        )
        self._discover_wheel_joints(client_id)
        return self.body_id

    def _discover_wheel_joints(self, client_id: int):
        n = p.getNumJoints(self.body_id, physicsClientId=client_id)
        for i in range(n):
            info = p.getJointInfo(self.body_id, i, physicsClientId=client_id)
            if info[2] == p.JOINT_REVOLUTE:
                self._wheel_joints.append(i)

    def set_velocity(self, linear: float, angular: float, client_id: int):
        """
        Differential-drive style velocity command.
        Left wheels get (linear - angular), right wheels get (linear + angular).
        Splits wheel list in half as left/right approximation.
        """
        if not self._wheel_joints:
            return
        mid = len(self._wheel_joints) // 2
        left_joints = self._wheel_joints[:mid]
        right_joints = self._wheel_joints[mid:]
        left_vel = linear - angular
        right_vel = linear + angular
        for j in left_joints:
            p.setJointMotorControl2(
                self.body_id, j,
                p.VELOCITY_CONTROL,
                targetVelocity=left_vel,
                force=20,
                physicsClientId=client_id,
            )
        for j in right_joints:
            p.setJointMotorControl2(
                self.body_id, j,
                p.VELOCITY_CONTROL,
                targetVelocity=right_vel,
                force=20,
                physicsClientId=client_id,
            )

    def stop(self, client_id: int):
        self.set_velocity(0.0, 0.0, client_id)

    def get_pose(self, client_id: int) -> tuple[tuple, tuple]:
        pos, orn = p.getBasePositionAndOrientation(self.body_id, physicsClientId=client_id)
        return pos, orn

    def get_velocity(self, client_id: int) -> tuple[tuple, tuple]:
        lin, ang = p.getBaseVelocity(self.body_id, physicsClientId=client_id)
        return lin, ang
