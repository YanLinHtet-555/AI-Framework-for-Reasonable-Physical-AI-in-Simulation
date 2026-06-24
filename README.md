# AI Framework for Reasonable Physical AI in Simulation

## Phase 1 — Foundation & Environment Setup

### Project Structure

```text
├── config/             # SimConfig, AgentConfig, AppConfig + YAML loader
├── simulation/
│   ├── environment.py  # PyBullet session, sensor capture
│   ├── robot.py        # URDF robot wrapper + velocity control
│   ├── sensors.py      # SensorBundle dataclasses (RGB, Depth, Position, Collision)
│   └── worlds/
│       └── basic_world.py   # Flat plane + box obstacles
├── perception/         # PerceptionState + PerceptionLayer ABC
├── world_model/        # WorldModel: entity tracking with velocity estimation
├── reasoning/          # Action, Goal, ReasoningLayer ABC
├── safety/             # SafetyRule ABC + built-in rules + SafetyLayer gate
├── explanation/        # DecisionRecord + TemplateExplainer
├── scenarios/          # Scenario ABC for evaluation runs
├── metrics/            # MetricsCollector + EpisodeMetrics
├── tests/              # pytest integration tests
└── main.py             # Phase 1 demo entry point
```

### Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run demo (with GUI)
python main.py

# Run headless
python main.py --no-gui --steps 200

# Run tests
pytest tests/ -v
```

### Simulator

Uses **PyBullet** (pip-installable, Windows compatible).
Robot: `r2d2.urdf` from `pybullet_data`.
World: flat plane with 4 static box obstacles.

### Sensors

| Sensor       | Output             | Python Type          |
| ------------ | ------------------ | -------------------- |
| RGB Camera   | `RGBFrame.data`    | `np.ndarray` (H,W,3) |
| Depth Camera | `DepthFrame.data`  | `np.ndarray` (H,W)   |
| Position     | `PositionReading`  | dataclass            |
| Collision    | `CollisionReading` | dataclass            |

### Decision Pipeline

```text
SensorBundle -> PerceptionState -> WorldModel -> ReasoningLayer
    -> SafetyLayer -> Action -> ExplanationLayer -> MetricsCollector
```

### Next Phase

Phase 2 adds a real perception layer: YOLOv8 object detection on RGB frames
and occupancy grid construction from depth data.
