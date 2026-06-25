"""
depth_to_occupancy_grid: back-projects depth pixels to a top-down 2D occupancy grid.

Grid is 100x100 cells, 0.1 m/cell, centred on the robot.
Camera is mounted at 0.3 m height with a 60-degree horizontal FOV.
Every 4th pixel is processed for speed.
Only points between 0.05 m and 0.8 m above the ground plane are treated as obstacles.
Returns a float32 array where 1 = obstacle, 0 = free.
"""
from __future__ import annotations

import math
import numpy as np


def depth_to_occupancy_grid(
    depth_data: np.ndarray,
    robot_yaw: float,
    robot_position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    fov_deg: float = 60.0,
    camera_height: float = 0.3,
    grid_size: int = 100,
    cell_size: float = 0.1,
    height_min: float = 0.05,
    height_max: float = 0.8,
    subsample: int = 4,
) -> np.ndarray:
    """Back-project a depth image into a top-down 2-D occupancy grid.

    Parameters
    ----------
    depth_data:
        (H, W) float32 array of metric distances from the camera.
    robot_yaw:
        Robot heading in radians (world frame).
    robot_position:
        (x, y, z) robot world position; only x and y are used for grid centring.
    fov_deg:
        Horizontal field of view in degrees.
    camera_height:
        Height of the camera above the ground plane (metres).
    grid_size:
        Side length of the square grid in cells.
    cell_size:
        Real-world size of each cell in metres.
    height_min / height_max:
        Obstacle height band above the ground (metres).
    subsample:
        Take every `subsample`-th pixel in both dimensions.

    Returns
    -------
    np.ndarray
        (grid_size, grid_size) float32 array; 1 = obstacle, 0 = free.
    """
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)

    H, W = depth_data.shape
    fov_rad = math.radians(fov_deg)

    # Half-extents of the grid in world metres
    half_extent = (grid_size * cell_size) / 2.0  # e.g. 5.0 m

    rx, ry = robot_position[0], robot_position[1]

    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)

    # Iterate over sub-sampled pixels
    for row in range(0, H, subsample):
        for col in range(0, W, subsample):
            d = float(depth_data[row, col])
            if d <= 0.0 or not math.isfinite(d):
                continue

            # Normalised pixel coordinates in [-0.5, 0.5]
            u = (col / W) - 0.5          # horizontal, right = positive
            v = (row / H) - 0.5          # vertical,   down  = positive

            # Angle of this ray in the camera frame
            angle_h = u * fov_rad
            # Vertical angle derived from horizontal FOV + aspect ratio
            aspect = W / H
            fov_v_rad = fov_rad / aspect
            angle_v = v * fov_v_rad

            # 3-D point in the camera (forward-facing) frame
            # x_cam = forward, y_cam = left, z_cam = up
            x_cam = d * math.cos(angle_h) * math.cos(angle_v)
            y_cam = -d * math.sin(angle_h)  # right pixel → negative y_cam
            z_cam = -d * math.sin(angle_v)  # down pixel  → negative z_cam

            # Height above ground
            height_above_ground = camera_height + z_cam
            if height_above_ground < height_min or height_above_ground > height_max:
                continue

            # Rotate from camera frame to world frame using robot yaw
            x_world = rx + cos_yaw * x_cam - sin_yaw * y_cam
            y_world = ry + sin_yaw * x_cam + cos_yaw * y_cam

            # Convert world position to grid cell (grid is centred on robot)
            gx = int((x_world - rx + half_extent) / cell_size)
            gy = int((y_world - ry + half_extent) / cell_size)

            if 0 <= gx < grid_size and 0 <= gy < grid_size:
                grid[gy, gx] = 1.0

    return grid
