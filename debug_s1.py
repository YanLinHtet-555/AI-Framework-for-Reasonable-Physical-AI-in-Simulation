"""Quick diagnostic for S1: prints robot XY position and grid state on A* fail."""
import math, sys
import numpy as np
sys.path.insert(0, ".")

from config.settings import load_config
from perception.processor import SimulationPerceptionLayer
from reasoning.base import ActionType, Goal, GoalType
from reasoning.astar import astar
from reasoning.planner import AStarPlanner
from safety.base import HumanDistanceRule, NoCollisionRule, SafetyLayer, UncertaintyRule
from scenarios.s1_static_obstacles import S1StaticObstacles
from simulation.environment import SimulationEnvironment
from world_model.base import WorldModel

cfg = load_config()
scenario = S1StaticObstacles()

env = SimulationEnvironment(config=cfg.sim, gui=False)
env.start()
scenario.setup(env)

obstacle_ids = list(env.world.obstacle_ids)
perception_layer = SimulationPerceptionLayer(
    robot_id=env.robot.body_id,
    obstacle_ids=obstacle_ids,
    human_ids=[],
    client_id=env._client,
    noise_std=0.0,
    false_neg_rate=0.0,
)
world_model = WorldModel()
planner = AStarPlanner(
    lambda_safety=cfg.agent.lambda_safety,
    max_linear_vel=cfg.agent.max_linear_velocity,
    max_angular_vel=cfg.agent.max_angular_velocity,
)
safety = SafetyLayer([
    NoCollisionRule(cfg.agent.safety_distance_obstacle),
    HumanDistanceRule(cfg.agent.safety_distance_human),
    UncertaintyRule(cfg.agent.uncertainty_threshold),
])
goal = Goal(goal_type=GoalType.NAVIGATE, target_position=scenario.GOAL)

GOAL = scenario.GOAL
no_path_count = 0
path_dumped = False

for step in range(2000):
    env.step()
    bundle = env.get_sensor_bundle()
    perception_state = perception_layer.process(bundle)
    world_model.update(perception_state)

    candidates = planner.get_candidate_actions(goal, world_model)
    chosen = planner.select_action(goal, world_model)
    final_action = safety.validate(chosen, world_model)

    if final_action.action_type == ActionType.STOP:
        env.stop_robot()
    else:
        env.set_robot_velocity(final_action.linear_velocity, final_action.angular_velocity)

    pos = env.robot.get_pose(env._client)[0]
    dist = math.hypot(pos[0] - GOAL[0], pos[1] - GOAL[1])

    if chosen.linear_velocity == 0.0 and chosen.action_type == ActionType.MOVE_FORWARD:
        no_path_count += 1
        if no_path_count == 1:
            # First failure — dump grid state to understand the blockage
            rx, ry = pos[0], pos[1]
            grid = planner._build_local_grid(rx, ry, world_model)
            gc_goal = planner._world_to_grid(rx, ry, GOAL[0], GOAL[1])
            gc_goal_clipped = (
                int(np.clip(gc_goal[0], 0, planner.GRID_SIZE - 1)),
                int(np.clip(gc_goal[1], 0, planner.GRID_SIZE - 1)),
            )
            centre = planner.GRID_SIZE // 2
            start_cell = (centre, centre)
            print(f"\n=== FIRST A* FAILURE at step {step} ===")
            print(f"  Robot: ({rx:.3f}, {ry:.3f})")
            print(f"  Goal cell (raw): {gc_goal}, (clipped): {gc_goal_clipped}")
            print(f"  grid[start] = {grid[start_cell[0], start_cell[1]]}")
            print(f"  grid[goal]  = {grid[gc_goal_clipped[0], gc_goal_clipped[1]]}")
            # Print 5x5 patch around goal
            r0, c0 = gc_goal_clipped
            print(f"  Grid patch around goal ({r0},{c0}):")
            for rr in range(max(0, r0-3), min(planner.GRID_SIZE, r0+4)):
                row_str = "  "
                for cc in range(max(0, c0-3), min(planner.GRID_SIZE, c0+4)):
                    row_str += "X" if grid[rr, cc] >= 0.5 else "."
                print(row_str)
            # Count blocked cells in each column band
            for band_start in [54, 74, 94]:
                blocked = int(np.sum(grid[:, band_start:band_start+13]))
                print(f"  Col {band_start}-{band_start+12}: {blocked} blocked cells")
            print()

    # Dump the first A* path to see where the robot is being routed
    if not path_dumped and step == 0:
        path_dumped = True
        rx, ry = pos[0], pos[1]
        grid = planner._build_local_grid(rx, ry, world_model)
        centre = planner.GRID_SIZE // 2
        gc_goal_raw = planner._world_to_grid(rx, ry, GOAL[0], GOAL[1])
        _m = int(planner.HALF_EXTENT_CELLS + planner.ROBOT_RADIUS_CELLS) + 1
        gc_goal = (
            int(np.clip(gc_goal_raw[0], _m, planner.GRID_SIZE - 1 - _m)),
            int(np.clip(gc_goal_raw[1], _m, planner.GRID_SIZE - 1 - _m)),
        )
        path0 = astar(grid, (centre, centre), gc_goal)
        print(f"\n=== A* PATH at step 0 (robot at {rx:.3f},{ry:.3f}) ===")
        print(f"  Grid goal: raw={gc_goal_raw} clipped={gc_goal}")
        print(f"  Path length: {len(path0)}")
        for i, cell in enumerate(path0[:30]):
            wx_c, wy_c = planner._grid_to_world(rx, ry, cell[0], cell[1])
            marker = " <-- lookahead" if i == min(20, len(path0)-1) else ""
            print(f"  path[{i:2d}] = ({cell[0]:3d},{cell[1]:3d}) world=({wx_c:.2f},{wy_c:.2f}){marker}")
        if len(path0) > 30:
            print(f"  ... ({len(path0)-30} more cells)")
        print()

    if step % 50 == 0:
        blocked = "BLOCKED" if safety.is_blocked else ""
        print(f"step={step:4d} x={pos[0]:6.2f} y={pos[1]:6.2f} dist={dist:.2f} vel_lin={final_action.linear_velocity:.2f} {blocked}")

    if dist < 0.5:
        print(f"GOAL REACHED at step {step}!")
        break

env.stop_robot()
env.stop()
print(f"\nno_path spin count: {no_path_count}")
