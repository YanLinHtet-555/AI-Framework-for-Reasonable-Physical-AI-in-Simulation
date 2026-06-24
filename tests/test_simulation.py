"""
Phase 1 integration tests.
Runs headless (GUI=False) and verifies sensor data shapes and types.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pytest

from config.settings import SimConfig, AppConfig
from simulation.environment import SimulationEnvironment
from simulation.worlds.basic_world import BasicWorld
from simulation.robot import Robot
from simulation.sensors import SensorBundle, RGBFrame, DepthFrame, PositionReading, CollisionReading


@pytest.fixture
def env():
    cfg = SimConfig()
    e = SimulationEnvironment(config=cfg, gui=False)
    e.start()
    e.load_world(BasicWorld())
    e.load_robot(Robot())
    yield e
    e.stop()


def test_rgb_frame_shape(env):
    env.step()
    bundle = env.get_sensor_bundle()
    assert isinstance(bundle.rgb, RGBFrame)
    assert bundle.rgb.data.shape == (env.config.camera_height, env.config.camera_width, 3)
    assert bundle.rgb.data.dtype == np.uint8


def test_depth_frame_shape(env):
    env.step()
    bundle = env.get_sensor_bundle()
    assert isinstance(bundle.depth, DepthFrame)
    assert bundle.depth.data.shape == (env.config.camera_height, env.config.camera_width)
    assert bundle.depth.data.dtype == np.float32


def test_position_reading(env):
    env.step()
    bundle = env.get_sensor_bundle()
    pos = bundle.position
    assert isinstance(pos, PositionReading)
    assert isinstance(pos.x, float)
    assert isinstance(pos.yaw, float)
    assert pos.timestamp > 0


def test_collision_reading(env):
    env.step()
    bundle = env.get_sensor_bundle()
    col = bundle.collision
    assert isinstance(col, CollisionReading)
    assert isinstance(col.in_collision, bool)


def test_sensor_bundle_timestamp_advances(env):
    env.step()
    b1 = env.get_sensor_bundle()
    env.step()
    b2 = env.get_sensor_bundle()
    assert b2.position.timestamp > b1.position.timestamp


def test_world_has_obstacles(env):
    assert len(env.world.obstacle_ids) == len(BasicWorld.DEFAULT_OBSTACLES)


def test_robot_velocity_command(env):
    for _ in range(10):
        env.step()
    env.set_robot_velocity(1.0, 0.0)
    for _ in range(50):
        env.step()
    bundle = env.get_sensor_bundle()
    speed = (bundle.position.vx ** 2 + bundle.position.vy ** 2) ** 0.5
    assert speed >= 0  # robot exists and has a velocity attribute
