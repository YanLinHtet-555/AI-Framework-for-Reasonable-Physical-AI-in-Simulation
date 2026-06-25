import time
import numpy as np
import pybullet as p
import pybullet_data

from config.settings import SimConfig
from simulation.sensors import SensorBundle, RGBFrame, DepthFrame, PositionReading, CollisionReading
from simulation.robot import Robot
from simulation.worlds.basic_world import BasicWorld


class SimulationEnvironment:
    """
    Manages the PyBullet physics server, world loading, and sensor data collection.
    """

    def __init__(self, config: SimConfig, gui: bool = True):
        self.config = config
        self.gui = gui
        self._client: int = -1
        self.robot: Robot | None = None
        self.world: BasicWorld | None = None
        self._step_count: int = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        mode = p.GUI if self.gui else p.DIRECT
        self._client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self._client)
        p.setGravity(0, 0, self.config.gravity, physicsClientId=self._client)
        p.setTimeStep(self.config.time_step, physicsClientId=self._client)
        if self.gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=5,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=[0, 0, 0],
                physicsClientId=self._client,
            )

    def stop(self):
        if self._client >= 0:
            p.disconnect(self._client)
            self._client = -1

    def load_world(self, world: BasicWorld | None = None):
        self.world = world or BasicWorld()
        self.world.build(self._client)

    def load_robot(self, robot: Robot | None = None) -> int:
        self.robot = robot or Robot()
        return self.robot.load(self._client)

    # ------------------------------------------------------------------
    # Simulation loop
    # ------------------------------------------------------------------

    def step(self):
        p.stepSimulation(physicsClientId=self._client)
        self._step_count += 1
        if self.gui:
            time.sleep(self.config.time_step)

    @property
    def elapsed_time(self) -> float:
        return self._step_count * self.config.time_step

    # ------------------------------------------------------------------
    # Sensor bundle
    # ------------------------------------------------------------------

    def get_sensor_bundle(self) -> SensorBundle:
        t = self.elapsed_time
        return SensorBundle(
            rgb=self._capture_rgb(t),
            depth=self._capture_depth(t),
            position=self._read_position(t),
            collision=self._read_collision(t),
        )

    def _camera_matrices(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot.body_id, physicsClientId=self._client)
        euler = p.getEulerFromQuaternion(orn)
        yaw = euler[2]
        cam_pos = [pos[0], pos[1], pos[2] + 0.3]
        target = [
            pos[0] + np.cos(yaw),
            pos[1] + np.sin(yaw),
            pos[2] + 0.3,
        ]
        W, H = self.config.camera_width, self.config.camera_height
        view = p.computeViewMatrix(cam_pos, target, [0, 0, 1], physicsClientId=self._client)
        proj = p.computeProjectionMatrixFOV(
            self.config.camera_fov, W / H,
            self.config.camera_near, self.config.camera_far,
            physicsClientId=self._client,
        )
        return view, proj, W, H

    def _capture_rgb(self, t: float) -> RGBFrame:
        view, proj, W, H = self._camera_matrices()
        _, _, rgba, _, _ = p.getCameraImage(W, H, view, proj, physicsClientId=self._client)
        rgb = np.array(rgba, dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
        return RGBFrame(data=rgb, width=W, height=H, timestamp=t)

    def _capture_depth(self, t: float) -> DepthFrame:
        view, proj, W, H = self._camera_matrices()
        near, far = self.config.camera_near, self.config.camera_far
        _, _, _, depth_raw, _ = p.getCameraImage(W, H, view, proj, physicsClientId=self._client)
        depth_norm = np.array(depth_raw, dtype=np.float32).reshape(H, W)
        # Convert OpenGL depth buffer [0,1] to metric distance
        depth_m = far * near / (far - (far - near) * depth_norm)
        return DepthFrame(data=depth_m, width=W, height=H, timestamp=t)

    def _read_position(self, t: float) -> PositionReading:
        pos, orn = p.getBasePositionAndOrientation(self.robot.body_id, physicsClientId=self._client)
        euler = p.getEulerFromQuaternion(orn)
        lin_vel, _ = p.getBaseVelocity(self.robot.body_id, physicsClientId=self._client)
        return PositionReading(
            x=pos[0], y=pos[1], z=pos[2],
            roll=euler[0], pitch=euler[1], yaw=euler[2],
            vx=lin_vel[0], vy=lin_vel[1], vz=lin_vel[2],
            timestamp=t,
        )

    def _read_collision(self, t: float) -> CollisionReading:
        contacts = p.getContactPoints(self.robot.body_id, physicsClientId=self._client)
        contacts = contacts or []
        plane_id = self.world.plane_id if self.world else -1
        contacts = [c for c in contacts if c[2] != plane_id]
        body_ids = list({c[2] for c in contacts})
        return CollisionReading(
            in_collision=len(contacts) > 0,
            contact_body_ids=body_ids,
            num_contacts=len(contacts),
            timestamp=t,
        )

    # ------------------------------------------------------------------
    # Robot control passthrough
    # ------------------------------------------------------------------

    def set_robot_velocity(self, linear: float, angular: float):
        self.robot.set_velocity(linear, angular, self._client)

    def stop_robot(self):
        self.robot.stop(self._client)
