"""
run_episode: executes a single scenario episode and returns a status string.

Full pipeline per step:
  scenario.update → env.step → get_sensor_bundle → perception_layer.process
  → world_model.update → planner.select_action → safety.validate
  → env.set_robot_velocity / stop_robot → explainer.explain → metrics.record_step
"""
from __future__ import annotations

import math

from config.settings import AppConfig
from explanation.base import DecisionRecord, TemplateExplainer
from metrics.collector import MetricsCollector
from perception.processor import SimulationPerceptionLayer
from reasoning.base import ActionType, Goal, GoalType
from reasoning.planner import AStarPlanner
from safety.base import HumanDistanceRule, NoCollisionRule, SafetyLayer, UncertaintyRule
from scenarios.base import Scenario
from simulation.environment import SimulationEnvironment
from world_model.base import WorldModel


def run_episode(
    scenario: Scenario,
    cfg: AppConfig,
    metrics: MetricsCollector,
    gui: bool = False,
    max_steps: int = 2000,
) -> str:
    """Run a full episode for *scenario* and return a one-line status string.

    Parameters
    ----------
    scenario:
        The scenario to run (provides setup, update, is_complete, is_success).
    cfg:
        Application configuration (sim settings + agent hyperparameters).
    metrics:
        Metrics collector — a new episode is registered at the start.
    gui:
        If True, use PyBullet GUI; otherwise headless (DIRECT).
    max_steps:
        Hard cap on the number of simulation steps.

    Returns
    -------
    str
        A short human-readable status line (e.g. "s1 | SUCCESS | 42 steps").
    """
    ep = metrics.new_episode(scenario.name)

    env = SimulationEnvironment(config=cfg.sim, gui=gui)
    env.start()

    try:
        # ------------------------------------------------------------------
        # Scene initialisation
        # ------------------------------------------------------------------
        scenario.setup(env)

        obstacle_ids = list(env.world.obstacle_ids)

        perception_layer = SimulationPerceptionLayer(
            robot_id=env.robot.body_id,
            obstacle_ids=obstacle_ids,
            human_ids=list(scenario.human_ids),
            client_id=env._client,
            noise_std=scenario.noise_std,
            false_neg_rate=scenario.false_neg_rate,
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
        explainer = TemplateExplainer()

        goal = Goal(
            goal_type=GoalType.NAVIGATE,
            target_position=scenario.GOAL,
            description=f"Navigate to {scenario.GOAL}",
        )

        # ------------------------------------------------------------------
        # Main loop
        # ------------------------------------------------------------------
        step = 0
        while step < max_steps and not scenario.is_complete(env):
            # 1. Dynamic scenario update (move humans / obstacles)
            scenario.update(env)

            # 2. Physics step
            env.step()

            # 3. Sensor bundle
            bundle = env.get_sensor_bundle()

            # 4. Sync human IDs (scenario may add/remove humans mid-episode)
            perception_layer.human_ids = list(scenario.human_ids)

            # 5. Perception
            perception_state = perception_layer.process(bundle)

            # 6. World model update
            world_model.update(perception_state)

            # 7. Reasoning
            candidates = planner.get_candidate_actions(goal, world_model)
            chosen = planner.select_action(goal, world_model)

            # 8. Safety gate
            final_action = safety.validate(chosen, world_model)

            # 9. Execute
            if final_action.action_type == ActionType.STOP:
                env.stop_robot()
            else:
                env.set_robot_velocity(
                    final_action.linear_velocity,
                    final_action.angular_velocity,
                )

            # 10. Explanation
            record = DecisionRecord(
                step=step,
                goal=goal,
                candidates=candidates,
                chosen=chosen,
                safety_violations=safety.last_violations,
                final_action=final_action,
                timestamp=bundle.position.timestamp,
            )
            explainer.explain(record)
            ep.explanation_records += 1

            # 11. Metrics
            metrics.record_step(
                in_collision=bundle.collision.in_collision,
                safety_blocked=safety.is_blocked,
            )

            step += 1

        # ------------------------------------------------------------------
        # Episode conclusion
        # ------------------------------------------------------------------
        success = scenario.is_success(env)
        metrics.finish_episode(success=success, elapsed_time=env.elapsed_time)

        status = "SUCCESS" if success else "TIMEOUT/FAIL"
        line = (
            f"{scenario.name:25s} | {status:12s} | "
            f"steps={ep.total_steps:5d} | "
            f"collisions={ep.collision_count:3d} | "
            f"safety_score={ep.safety_score:.3f} | "
            f"time={ep.completion_time:.1f}s"
        )
        print(line)
        return line

    finally:
        env.stop_robot()
        env.stop()
