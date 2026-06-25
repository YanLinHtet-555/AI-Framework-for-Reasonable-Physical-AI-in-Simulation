"""
run_all.py — Entry point that runs all 4 scenarios sequentially.

Usage
-----
    python run_all.py                  # headless
    python run_all.py --gui            # with PyBullet GUI
    python run_all.py --lambda 2.0     # tune safety weight
    python run_all.py --steps 3000     # override max steps per episode
    python run_all.py --config cfg.yaml
"""
from __future__ import annotations

import argparse
import json
import os

from config.settings import load_config
from metrics.analyzer import Analyzer
from metrics.collector import MetricsCollector
from scenarios.runner import run_episode
from scenarios.s1_static_obstacles import S1StaticObstacles
from scenarios.s2_human_aware import S2HumanAware
from scenarios.s3_dynamic_env import S3DynamicEnv
from scenarios.s4_uncertainty import S4Uncertainty


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Robotics Framework — Phase 2–8 runner")
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    parser.add_argument("--gui", action="store_true", help="Run with PyBullet GUI")
    parser.add_argument(
        "--lambda",
        dest="lambda_safety",
        type=float,
        default=None,
        help="Override safety weight lambda_safety",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2000,
        help="Maximum simulation steps per episode (default: 2000)",
    )
    parser.add_argument("--log-dir", default="logs", help="Directory for output files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = load_config(args.config)
    cfg.gui = args.gui
    if args.lambda_safety is not None:
        cfg.agent.lambda_safety = args.lambda_safety

    os.makedirs(args.log_dir, exist_ok=True)
    metrics = MetricsCollector(log_dir=args.log_dir)

    scenarios = [
        S1StaticObstacles(),
        S2HumanAware(),
        S3DynamicEnv(),
        S4Uncertainty(),
    ]

    print("=" * 80)
    print("  AI Framework for Reasonable Physical AI in Simulation")
    print("  Phase 2–8 — Running all scenarios")
    print("=" * 80)
    print(f"  GUI      : {cfg.gui}")
    print(f"  lambda   : {cfg.agent.lambda_safety}")
    print(f"  max_steps: {args.steps}")
    print("=" * 80)
    print()

    for scenario in scenarios:
        run_episode(
            scenario=scenario,
            cfg=cfg,
            metrics=metrics,
            gui=cfg.gui,
            max_steps=args.steps,
        )

    # ------------------------------------------------------------------
    # Print summary table
    # ------------------------------------------------------------------
    print()
    print("=" * 80)
    print("  Summary")
    print("=" * 80)
    analyzer = Analyzer(metrics)
    print(analyzer.summary_table())
    print()

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------
    json_path = os.path.join(args.log_dir, "results.json")
    episodes_data = [ep.summary() for ep in metrics._episodes]
    with open(json_path, "w") as f:
        json.dump(episodes_data, f, indent=2)
    print(f"Results saved to {json_path}")


if __name__ == "__main__":
    main()
