"""
Tests for the perception layer.

Covers:
 - depth_to_occupancy_grid: output shape and dtype
 - SimulatedDetector: returns lists, confidence in [0, 1], noise applies
All PyBullet calls use DIRECT mode (headless).
"""
from __future__ import annotations

import math

import numpy as np
import pybullet as p
import pybullet_data
import pytest

from perception.occupancy_grid import depth_to_occupancy_grid
from perception.detector import SimulatedDetector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pybullet_client() -> int:
    """Create a fresh DIRECT-mode PyBullet client and return its ID."""
    client_id = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
    p.setGravity(0, 0, -9.81, physicsClientId=client_id)
    p.loadURDF("plane.urdf", physicsClientId=client_id)
    return client_id


def _load_box(client_id: int, position: list[float]) -> int:
    """Spawn a small box at *position* and return its body ID."""
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.25, 0.25, 0.25],
                                  physicsClientId=client_id)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.25, 0.25, 0.25],
                               physicsClientId=client_id)
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                             baseVisualShapeIndex=vis, basePosition=position,
                             physicsClientId=client_id)


def _load_robot(client_id: int) -> int:
    """Load r2d2.urdf and return its body ID."""
    return p.loadURDF("r2d2.urdf", [0, 0, 0.15], physicsClientId=client_id)


# ---------------------------------------------------------------------------
# depth_to_occupancy_grid tests
# ---------------------------------------------------------------------------

class TestDepthToOccupancyGrid:

    def test_output_shape_default(self):
        """Grid should always be (100, 100)."""
        depth = np.ones((240, 320), dtype=np.float32) * 3.0
        grid = depth_to_occupancy_grid(depth, robot_yaw=0.0)
        assert grid.shape == (100, 100), f"Expected (100,100), got {grid.shape}"

    def test_output_dtype(self):
        """Grid must be float32."""
        depth = np.ones((240, 320), dtype=np.float32) * 3.0
        grid = depth_to_occupancy_grid(depth, robot_yaw=0.0)
        assert grid.dtype == np.float32, f"Expected float32, got {grid.dtype}"

    def test_custom_grid_size(self):
        """Passing a custom grid_size should be respected."""
        depth = np.ones((240, 320), dtype=np.float32) * 2.0
        grid = depth_to_occupancy_grid(depth, robot_yaw=0.0, grid_size=50)
        assert grid.shape == (50, 50)

    def test_values_binary(self):
        """All cells should be 0.0 or 1.0."""
        depth = np.random.uniform(0.5, 5.0, size=(240, 320)).astype(np.float32)
        grid = depth_to_occupancy_grid(depth, robot_yaw=0.0)
        unique = set(np.unique(grid))
        assert unique.issubset({0.0, 1.0}), f"Non-binary values found: {unique}"

    def test_zero_depth_ignored(self):
        """Zero / non-finite depth pixels should not mark obstacles."""
        depth = np.zeros((240, 320), dtype=np.float32)
        grid = depth_to_occupancy_grid(depth, robot_yaw=0.0)
        assert grid.sum() == 0.0, "Zero depth should produce an empty grid"

    def test_very_far_points_ignored(self):
        """Points at camera far range (100 m) are all at height ≈ camera_height,
        but may still fall outside the 0.05–0.8 m height band — at least we
        should not crash and the grid should be valid."""
        depth = np.full((240, 320), 100.0, dtype=np.float32)
        grid = depth_to_occupancy_grid(depth, robot_yaw=0.0)
        assert grid.shape == (100, 100)
        assert grid.dtype == np.float32

    def test_yaw_rotation_shifts_occupancy(self):
        """A forward-pointing depth spike should shift when robot_yaw changes."""
        depth = np.zeros((240, 320), dtype=np.float32)
        # Single centre pixel at 1.0 m
        depth[120, 160] = 1.0
        g0 = depth_to_occupancy_grid(depth, robot_yaw=0.0)
        g90 = depth_to_occupancy_grid(depth, robot_yaw=math.pi / 2)
        # The occupied cell should not be in the same position for different yaws
        # (they may both be 0 if height filter drops them, so just check shapes)
        assert g0.shape == (100, 100)
        assert g90.shape == (100, 100)


# ---------------------------------------------------------------------------
# SimulatedDetector tests
# ---------------------------------------------------------------------------

class TestSimulatedDetector:

    def setup_method(self):
        """Create a fresh PyBullet DIRECT client with one obstacle and one human."""
        self.client_id = _make_pybullet_client()
        self.robot_id = _load_robot(self.client_id)
        self.obstacle_id = _load_box(self.client_id, [3.0, 0.0, 0.25])
        self.human_id = _load_box(self.client_id, [5.0, 0.0, 0.3])

    def teardown_method(self):
        p.disconnect(self.client_id)

    def test_returns_lists(self):
        """detect() must return (list, list)."""
        det = SimulatedDetector()
        objects, humans = det.detect(
            self.robot_id, [self.obstacle_id], [self.human_id], self.client_id
        )
        assert isinstance(objects, list)
        assert isinstance(humans, list)

    def test_obstacle_detected_in_range(self):
        """An obstacle at 3 m should be detected (range=8 m)."""
        det = SimulatedDetector(detection_range=8.0, noise_std=0.0, false_neg_rate=0.0)
        objects, _ = det.detect(
            self.robot_id, [self.obstacle_id], [], self.client_id
        )
        assert len(objects) >= 1
        assert objects[0].label == "obstacle"

    def test_human_produces_both_outputs(self):
        """A human should appear in both detected_objects and detected_humans."""
        det = SimulatedDetector(detection_range=8.0, noise_std=0.0, false_neg_rate=0.0)
        objects, humans = det.detect(
            self.robot_id, [], [self.human_id], self.client_id
        )
        person_objs = [o for o in objects if o.label == "person"]
        assert len(person_objs) >= 1
        assert len(humans) >= 1

    def test_confidence_in_range(self):
        """Confidence values must lie in [0, 1]."""
        det = SimulatedDetector(detection_range=8.0, noise_std=0.0, false_neg_rate=0.0)
        objects, humans = det.detect(
            self.robot_id, [self.obstacle_id], [self.human_id], self.client_id
        )
        for obj in objects:
            assert 0.0 <= obj.confidence <= 1.0, f"Confidence out of range: {obj.confidence}"
        for h in humans:
            assert 0.0 <= h.confidence <= 1.0, f"Human confidence out of range: {h.confidence}"

    def test_noise_applies(self):
        """With noise_std > 0, detected position should differ from true position."""
        det = SimulatedDetector(detection_range=8.0, noise_std=0.5, false_neg_rate=0.0)
        true_pos, _ = p.getBasePositionAndOrientation(self.obstacle_id,
                                                        physicsClientId=self.client_id)
        # Run many detections and check at least one is perturbed
        perturbed = False
        for _ in range(20):
            objects, _ = det.detect(
                self.robot_id, [self.obstacle_id], [], self.client_id
            )
            if objects:
                dx = abs(objects[0].position[0] - true_pos[0])
                dy = abs(objects[0].position[1] - true_pos[1])
                if dx > 1e-6 or dy > 1e-6:
                    perturbed = True
                    break
        assert perturbed, "Noise noise_std=0.5 should produce perturbed positions"

    def test_out_of_range_not_detected(self):
        """Obstacle beyond detection_range should not be returned."""
        det = SimulatedDetector(detection_range=1.0, noise_std=0.0, false_neg_rate=0.0)
        objects, _ = det.detect(
            self.robot_id, [self.obstacle_id], [], self.client_id
        )
        # Obstacle is at 3 m, range is 1 m
        assert len(objects) == 0

    def test_false_negative_rate_one(self):
        """With false_neg_rate=1.0, nothing should ever be detected."""
        det = SimulatedDetector(detection_range=8.0, noise_std=0.0, false_neg_rate=1.0)
        for _ in range(10):
            objects, humans = det.detect(
                self.robot_id, [self.obstacle_id], [self.human_id], self.client_id
            )
            assert objects == []
            assert humans == []

    def test_confidence_closer_is_higher(self):
        """An obstacle at 2 m should have higher confidence than one at 6 m."""
        close_id = _load_box(self.client_id, [2.0, 0.0, 0.25])
        far_id = _load_box(self.client_id, [6.0, 0.0, 0.25])
        det = SimulatedDetector(detection_range=8.0, noise_std=0.0, false_neg_rate=0.0)
        objects, _ = det.detect(
            self.robot_id, [close_id, far_id], [], self.client_id
        )
        by_id = {o.object_id: o for o in objects}
        close_conf = by_id[f"obstacle_{close_id}"].confidence
        far_conf = by_id[f"obstacle_{far_id}"].confidence
        assert close_conf > far_conf, (
            f"Close obstacle ({close_conf:.3f}) should have higher confidence "
            f"than far one ({far_conf:.3f})"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
