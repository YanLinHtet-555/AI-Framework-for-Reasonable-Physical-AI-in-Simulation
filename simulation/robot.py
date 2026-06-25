import math
import pybullet as p
import pybullet_data


class Robot:
    """
    Wraps a PyBullet-loaded URDF robot.
    Movement uses resetBaseVelocity so it works with any URDF model.
    """

    def __init__(self, urdf: str = "r2d2.urdf", start_pos=(0, 0, 0.15), start_orn=(0, 0, 0, 1)):
        self.urdf = urdf
        self.start_pos = start_pos
        self.start_orn = start_orn
        self.body_id: int = -1

    def load(self, client_id: int) -> int:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
        self.body_id = p.loadURDF(
            self.urdf,
            self.start_pos,
            self.start_orn,
            physicsClientId=client_id,
        )
        return self.body_id

    def set_velocity(self, linear: float, angular: float, client_id: int):
        """
        Set base velocity directly in world frame.
        linear  = forward speed (m/s)
        angular = yaw rate (rad/s, positive = counter-clockwise)
        """
        _, orn = p.getBasePositionAndOrientation(self.body_id, physicsClientId=client_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        vx = linear * math.cos(yaw)
        vy = linear * math.sin(yaw)
        p.resetBaseVelocity(
            self.body_id,
            linearVelocity=[vx, vy, 0],
            angularVelocity=[0, 0, angular],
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
