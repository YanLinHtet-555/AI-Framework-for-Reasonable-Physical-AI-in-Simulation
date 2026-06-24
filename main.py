"""
Phase 1 demo: launches the simulation, drives the robot forward for N steps,
and prints a sensor + safety status report each second.
"""
import sys
import argparse

from config.settings import load_config
from simulation.environment import SimulationEnvironment
from simulation.worlds.basic_world import BasicWorld
from simulation.robot import Robot
from world_model.base import WorldModel
from safety.base import SafetyLayer, NoCollisionRule, HumanDistanceRule
from explanation.base import TemplateExplainer, DecisionRecord
from reasoning.base import Action, ActionType, Goal, GoalType
from metrics.collector import MetricsCollector


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 1 simulation demo")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument("--no-gui", action="store_true", help="Run headless")
    parser.add_argument("--steps", type=int, default=500, help="Simulation steps")
    return parser.parse_args()


def demo_action(step: int) -> Action:
    """Simple scripted policy: drive forward, turn every 100 steps."""
    if step % 200 < 100:
        return Action(ActionType.MOVE_FORWARD, linear_velocity=1.5, angular_velocity=0.0,
                      utility=0.8, risk=0.1)
    else:
        return Action(ActionType.TURN_LEFT, linear_velocity=0.0, angular_velocity=0.8,
                      utility=0.5, risk=0.05)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.no_gui:
        cfg.gui = False
    if args.steps:
        cfg.max_steps = args.steps

    env = SimulationEnvironment(config=cfg.sim, gui=cfg.gui)
    world_model = WorldModel()
    safety = SafetyLayer([NoCollisionRule(cfg.agent.safety_distance_obstacle),
                          HumanDistanceRule(cfg.agent.safety_distance_human)])
    explainer = TemplateExplainer()
    metrics = MetricsCollector(log_dir=cfg.log_dir)
    ep = metrics.new_episode("phase1_demo")

    goal = Goal(GoalType.NAVIGATE, target_position=(5.0, 0.0, 0.0), description="Drive forward")

    print("=" * 60)
    print("  AI Framework — Phase 1 Demo")
    print("=" * 60)

    env.start()
    env.load_world(BasicWorld())
    env.load_robot(Robot())

    print_interval = max(1, cfg.max_steps // 10)

    try:
        for step in range(cfg.max_steps):
            env.step()
            bundle = env.get_sensor_bundle()

            # --- Perception (stub: use position sensor directly) ---
            from perception.base import PerceptionState
            perception = PerceptionState(
                robot_position=(bundle.position.x, bundle.position.y, bundle.position.z),
                robot_yaw=bundle.position.yaw,
                timestamp=bundle.position.timestamp,
            )
            world_model.update(perception)

            # --- Reasoning (scripted policy for Phase 1) ---
            planned = demo_action(step)

            # --- Safety gate ---
            final_action = safety.validate(planned, world_model)

            # --- Execute ---
            if final_action.action_type == ActionType.STOP:
                env.stop_robot()
            else:
                env.set_robot_velocity(final_action.linear_velocity, final_action.angular_velocity)

            # --- Explanation ---
            record = DecisionRecord(
                step=step,
                goal=goal,
                candidates=[planned],
                chosen=planned,
                safety_violations=safety.last_violations,
                final_action=final_action,
                timestamp=bundle.position.timestamp,
            )
            explanation = explainer.explain(record)

            # --- Metrics ---
            metrics.record_step(
                in_collision=bundle.collision.in_collision,
                safety_blocked=safety.is_blocked,
            )

            # --- Console output every print_interval steps ---
            if step % print_interval == 0:
                pos = bundle.position
                print(f"\nStep {step:>4} | t={pos.timestamp:.2f}s")
                print(f"  Position : ({pos.x:.2f}, {pos.y:.2f}, {pos.z:.2f})  yaw={pos.yaw:.2f}rad")
                print(f"  Collision: {bundle.collision.in_collision}  contacts={bundle.collision.num_contacts}")
                print(f"  Action   : {final_action.action_type.value}")
                print(f"  Safety   : {'BLOCKED' if safety.is_blocked else 'OK'}")
                print(f"  Explain  : {explanation}")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        env.stop_robot()
        metrics.finish_episode(success=True, elapsed_time=env.elapsed_time)
        env.stop()

    print("\n" + "=" * 60)
    print("  Episode complete. Metrics:")
    metrics.print_summary()
    metrics.save("phase1_demo.json")


if __name__ == "__main__":
    main()
