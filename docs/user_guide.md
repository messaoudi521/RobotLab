# RobotLab User Guide

RobotLab is a small interactive demo for checking serial-arm reachability, workspace quality, and basic Cartesian IK behavior.

## Install and Launch

```bash
pip install -r requirements.txt
python main.py
```

## Kinematics Tab

Use this tab to move the robot and solve Cartesian targets.

- Robot Selection chooses between the youBot, SCARA, and Planar 3R models.
- Kinematic Convention switches the displayed FK convention where supported.
- Forward Kinematics inputs set joint values directly.
- Inverse Kinematics accepts X, Y, Z, Roll, Pitch, and Yaw target values.
- IK Solve uses the posture-aware solver with basic collision checks.
- Animate to Target creates a cubic joint-space move to the solved pose.

For 5-DOF robots, exact Cartesian position is prioritized over perfect roll/pitch/yaw matching. This keeps demo poses natural instead of forcing contorted wrist shapes.

## Visualization Tab

Use this tab to inspect the arm and the surrounding workspace.

- Coordinate Frames shows local frames along the chain.
- PoE Screw Axes shows the model's screw axes.
- Jacobian Velocity Vectors shows local velocity directions.
- Manipulability Ellipsoid shows directional dexterity at the current pose.
- Workspace Cloud samples reachable positions.
- Reachability Map splits sampled points into stronger and weaker regions.
- Singularity Heat Map highlights low singular-value regions.

## Trajectory Tab

Capture a start and target joint configuration, choose cubic or quintic interpolation, then animate the motion. The main Cartesian target animation also checks basic collision before starting.

## Robot Tab

Inspect or edit link lengths and joint limits. Apply Configuration rebuilds the selected model with the entered dimensions.

## Validation Tab

Run the local test suite, Jacobian finite-difference validation, and simple timing checks from inside the GUI.

## Scripted Use

```python
import numpy as np

from models.youbot import YouBotArm
from kinematics.forward import fk_poe
from kinematics.numerical_ik import solve_natural_ik
from mathlib.so3 import rpy_to_rot

robot = YouBotArm()

target = np.eye(4)
target[:3, :3] = rpy_to_rot(0.0, 1.57, 0.0)
target[:3, 3] = [0.30, 0.00, 0.30]

q, ok, info = solve_natural_ik(robot, target, np.zeros(robot.n_joints))
T = fk_poe(robot.M, robot.Slist, q)

print(ok, info["position_error"])
print(T[:3, 3])
```

## Manufacturing-Style Demo

Run:

```bash
python examples/factory_cell_reachability.py
```

The script checks a small fixture target grid and reports which points are reachable with collision-free natural IK.
