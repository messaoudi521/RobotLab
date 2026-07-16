# RobotLab: A Multi-DOF Robotic Manipulator Analysis Framework

**A Modular Research Framework for Serial Manipulator Analysis**

[![Tests](https://github.com/Messaoudi521/RobotLab/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Messaoudi521/RobotLab/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)

---

<p align="center">
  <img src="images/hero-manipulability-ellipsoid.png" alt="RobotLab manipulability ellipsoid visualization" width="800">
<p align="center">
<p align="center"><i>Manipulability ellipsoid and coordinate frames rendered in the interactive 3D viewer</i><p align="center">

<p align="center">
  <img src="images/trajectory-demo.gif" alt="RobotLab live trajectory demonstration" width="800">
<p align="center">
<p align="center"><i>Live trajectory execution across the workspace</i><p align="center">

---

## Overview

RobotLab is an open, modular robotics framework for modeling, analyzing and visualizing serial manipulators using DH, MDH and Product of Exponentials formulations. It provides interactive tools for forward and inverse kinematics, workspace analysis, singularity detection, trajectory planning and benchmarking across multiple robot architectures.

**Latest release:** **v1.0**

---

## Why RobotLab?

RobotLab was developed to provide a lightweight yet research-oriented robotics framework that combines modern kinematic modeling, interactive visualization, and numerical analysis in a modular architecture suitable for education, research, and rapid algorithm prototyping.

Unlike many robotics toolboxes that focus on a single mathematical convention or robot model, RobotLab provides a unified interface supporting DH, Modified DH, and Product of Exponentials formulations while allowing multiple robot architectures to share the same computational pipeline.

---

## Gallery

### Interactive Workspace Analysis

![Workspace Analysis](images/workspace-analysis.png)

Monte Carlo sampling of the reachable workspace across thousands of joint configurations, showing where the end-effector can physically reach.

---

### Singularity Heat Map

![Singularity Map](images/singularity-analysis.png)

SVD-based singularity detection overlaid on the workspace, highlighting configurations where the Jacobian loses rank and manipulability drops toward zero.

---

### Reachability Mapping

![Reachability](images/reachability-map.png)

Reachability fraction estimation, showing the proportion of a target volume the manipulator can actually access given its joint limits and geometry.

---

### Robot Selection

![Robot Selection](images/robot-selection.png)

Switch between the Planar 3R, SCARA, and KUKA youBot models from a single interface — all three share the same `RobotModel` computational pipeline.

---

### Robot Configuration

![Robot Configuration](images/robot-configuration.png)

Interactive view for adjusting joint angles and inspecting the robot's current pose inside the PySide6 GUI.

---

## Key Features

- Multi-formulation robot modeling (DH / MDH / PoE)
- Forward and inverse kinematics
- Space and Body Jacobian computation
- Damped Least Squares inverse kinematics
- Workspace and reachability analysis
- Manipulability and singularity evaluation
- Polynomial trajectory generation
- Interactive 3D visualization
- Automated validation and benchmarking
- Research-oriented data export

---

## Demonstration

- Real-time Forward Kinematics
- Numerical Inverse Kinematics
- Workspace Analysis
- Reachability Mapping
- Manipulability Ellipsoid
- Trajectory Animation
- Jacobian Validation
- Matrix Export
- Multi-Robot Support

---

## Supported Robot Models

RobotLab uses a common abstract robot interface allowing different serial manipulators to share the same computational pipeline.

| Robot | DOF | Purpose | Kinematics |
|---|---|---|---|
| Planar 3R | 3 | Educational validation | DH / PoE |
| SCARA | 4 | Industrial simulation | DH / PoE |
| KUKA youBot | 5 | Research benchmark | DH / MDH / PoE |

All robots support:
- Forward kinematics
- Jacobian computation
- Workspace analysis
- Singularity evaluation
- Trajectory generation

### KUKA youBot Arm Parameters

| Parameter | Value |
|---|---|
| DOF | 5 revolute joints |
| L1 (Base to Shoulder) | 0.147 m |
| L2 (Shoulder to Elbow) | 0.155 m |
| L3 (Elbow to Wrist) | 0.135 m |
| L4 (Wrist to Flange) | 0.081 m |
| L5 (Flange to Gripper) | 0.137 m |
| Maximum Reach | 0.655 m |
| Joint 1 | −169° to +169° |
| Joint 2 | −65° to +90° |
| Joint 3 | −151° to +146° |
| Joint 4 | −102.5° to +102.5° |
| Joint 5 | −167.5° to +167.5° |
---

## Feature Status

| Feature | Status |
|---|---|
| Forward Kinematics (PoE / DH / MDH) | ✓ Implemented |
| Space & Body Jacobians | ✓ Implemented |
| Damped Least Squares IK | ✓ Implemented |
| Workspace generation (Monte Carlo) | ✓ Implemented |
| Manipulability index (Yoshikawa) | ✓ Implemented |
| Singularity detection (SVD) | ✓ Implemented |
| Reachability fraction estimation | ✓ Implemented |
| Jacobian numerical validation | ✓ Implemented |
| Cubic trajectory interpolation | ✓ Implemented |
| Quintic trajectory interpolation | ✓ Implemented |
| Comprehensive analysis reports | ✓ Implemented |
| Performance benchmark suite | ✓ Implemented |
| PySide6 interactive GUI (3 tabs) | ✓ Implemented |
| All 3D overlays (frames, screws, ellipsoid, etc.) | ✓ Implemented |
| Abstract RobotModel base class | ✓ Implemented |
| YAML configuration loading | ✓ Implemented |
| Session logging | ✓ Implemented |
| Unit test suite (19 tests) | ✓ Passing |
| CI (GitHub Actions) | ✓ Configured |
| Dynamics — M(q), g(q), C(q,q') | ◐ Partial implementation |
| Analytical IK | ○ Planned |
| RRT / RRT* path planning | ○ Planned |
| Full Euler-Lagrange dynamics | ○ Planned |
| Mesh collision detection | ○ Planned |

---


## Example Results

| Metric | Result |
|---|---|
| FK Position Agreement (DH vs. PoE) | < 1e-10 m |
| FK Orientation Agreement (DH vs. PoE) | < 1e-10 rad |
| Jacobian Error (analytical vs. finite difference) | < 1e-6 |
| Workspace Sampling | 5000 samples in 3-4 s |
| Forward Kinematics Speed | ~0.59 ms/evaluation |
| Jacobian Speed | < 1 ms/evaluation |

---


> **Benchmark Configuration**
>
> All performance benchmarks were obtained using:
>
> - **CPU:** AMD Ryzen 5 3550H with Radeon Vega Mobile Graphics (2.10 GHz)
> - **Python:** 3.14.6
> - **Operating System:** Windows 11 (64-bit)
>
> Actual performance may vary depending on processor architecture, Python version, BLAS implementation, and operating system.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Launch interactive GUI
python main.py

# Run unit tests
python -m pytest tests/ -v

# Headless health check
python smoke_test.py

# Validate Jacobian numerically
python kinematics/jacobian_validation.py
```

---

## Mathematical Foundation

### SO(3) — Rotation Group
| Operation | Location |
|---|---|
| Skew-symmetric map `omega -> [omega]_x` | `mathlib/so3.py` |
| Matrix exponential and logarithm mappings for SO(3) and SE(3) | `mathlib/so3.py` |
| Roll-Pitch-Yaw ↔ Rotation matrix | `mathlib/so3.py` |

### SE(3) — Rigid Body Motions
| Operation | Location |
|---|---|
| Adjoint representation `Ad_T` | `mathlib/se3.py` |
| Efficient homogeneous inverse | `mathlib/se3.py` |

### Differential Kinematics
| Quantity | Formula | Location |
|---|---|---|
| Space Jacobian | `J_s = [S_1, Ad_{e^{S_1 t1}} S_2, ...]` | `kinematics/jacobian.py` |
| Body Jacobian | `J_b = Ad_{T^{-1}} J_s` | `kinematics/jacobian.py` |
| Manipulability | `w = prod(sigma_i > eps)` | `analysis/dexterity.py` |
| Condition number | `kappa = sigma_max / sigma_min` | `analysis/dexterity.py` |
| Singularity measure | `sigma_min(J)` | `analysis/singularity.py` |

### Kinematic Conventions Compared
| Convention | Frame assignment | Advantages |
|---|---|---|
| **DH** (Denavit-Hartenberg) | Attached to links | Classical, widely taught |
| **MDH** (Modified DH, Craig) | Attached to joints | Preferred for dynamics derivation |
| **PoE** (Product of Exponentials) | Fixed space frame | Coordinate-frame-independent, geometrically elegant |

> **Note:** The PoE representation uses a coordinate-frame-independent
> parameterisation. This does not mean the robot is free from kinematic
> singularities — singular configurations are a property of the robot's
> geometry, not the mathematical representation.

---

## Project Structure

```
RobotLab/
|
+-- main.py                         Entry point
+-- smoke_test.py                   Headless health check (no GUI)
+-- requirements.txt
+-- README.md
|
+-- .github/                        GitHub Actions
|   +-- workflows/
|       +-- tests.yml               CI testing pipeline
|
+-- mathlib/                        Math foundation
|   +-- so3.py                      SO(3): skew, exp, log, RPY
|   +-- se3.py                      SE(3): exp, log, adjoint, inverse
|   +-- transforms.py               High-level pose helpers
|
+-- models/                         Robot definitions
|   +-- robot_model.py              Abstract RobotModel base class
|   +-- youbot.py                   KUKA youBot (PoE + DH/MDH)
|   +-- scara4d.py                  SCARA (4-DOF, R-R-P-R serial manipulator)
|   +-- planar3r.py                 Planar 3R (3-DOF, XY plane)
|   +-- dh_model.py                 Classical DH formulation
|   +-- mdh_model.py                Modified DH formulation
|
+-- kinematics/                     Core mathematics
|   +-- forward.py                  FK (PoE, DH, MDH)
|   +-- jacobian.py                 Space + Body Jacobians
|   +-- numerical_ik.py             Damped Least Squares solver
|   +-- jacobian_validation.py      Analytical vs finite-difference check
|   +-- screw_theory.py             Legacy SO/SE primitives
|
+-- analysis/                       Analysis layer
|   +-- workspace.py                Monte Carlo workspace sampling
|   +-- dexterity.py                Manipulability, condition number, ellipsoid
|   +-- singularity.py              SVD-based singularity detection
|   +-- reachability.py             Reachability fraction estimation
|   +-- benchmark.py                FK / Jacobian / IK / workspace timing
|   +-- reports.py                  Comprehensive AnalysisReport generator
|
+-- trajectory/                     Motion planning
|   +-- cubic.py                    Cubic polynomial (zero-velocity BCs)
|   +-- quintic.py                  Quintic polynomial (jerk control)
|
+-- dynamics/                       Dynamics (incremental implementation)
|   +-- mass_matrix.py              M(q)  -- diagonal approximation
|   +-- gravity.py                  g(q)  -- Jacobian-based approximation
|   +-- coriolis.py                 C(q,q') -- zero stub
|   +-- inverse_dynamics.py         tau = M*qdd + C*qd + g
|
+-- tests/                          Unit tests (19/19 passing)
|   +-- test_fk.py
|   +-- test_ik.py
|   +-- test_jacobian.py
|   +-- test_workspace.py
|   +-- test_trajectory.py          (6 trajectory tests)
|
+-- config/                         Configuration files
|   +-- youbot.yaml                 KUKA youBot physical parameters
|   +-- default.yaml                Simulation defaults
|   +-- colors.yaml                 Visualization color palette
|
+-- images/                         UI screenshots
|   +-- hero-manipulability-ellipsoid.png
|   +-- workspace-analysis.png
|   +-- singularity-analysis.png
|   +-- reachability-map.png
|   +-- robot-selection.png
|   +-- robot-configuration.png
|   +-- architecture-diagram.png
|   +-- trajectory-demo.gif
|
+-- utils/
|   +-- logger.py                   Session logger -> logs/session.log
|
+-- visualization/
    +-- robot3d.py                  Matplotlib 3D plotter (all overlays)
    +-- gui.py                      PySide6 main window (3 tabs)
```

---

## Architecture

RobotLab uses a unified architecture for all manipulators: a single `RobotModel` interface sits between the robot selector and the three implemented arms (3R, SCARA, youBot), feeding the same FK → Jacobian → IK → Workspace → Trajectory pipeline regardless of which robot is loaded.


<p align="center">
  <img src="images/architecture-diagram.png"
       alt="RobotLab layered architecture"
       width="900">
</p>
<p align="center"><i>Layered architecture showing the unified RobotModel pipeline shared by all supported manipulators.</i></p>

---

## Extending RobotLab

To load a different robot, subclass `RobotModel`:

```python
from models.robot_model import RobotModel
import numpy as np

class MyRobot(RobotModel):
    def __init__(self):
        super().__init__("My 5-DOF Robot")
        # Define link lengths, screw axes, joint limits
        self._rebuild()

    @property
    def n_joints(self): return 5
    # ... implement abstract properties
```

Then pass `MyRobot()` anywhere `YouBotArm()` is used.

---

## Dynamics Architecture

The `dynamics/` module follows an incremental implementation strategy, allowing increasingly accurate dynamic models to be integrated while preserving a stable software architecture.

**Current (approximations):**
- `M(q)` — diagonal mass matrix with estimated link masses
- `g(q)` — end-effector Jacobian gravity approximation
- `C(q, q')` — zero matrix stub
- `tau = M*qdd + C*qd + g` wired together

**Future (requires per-link inertia tensors):**
- Full Euler-Lagrange formulation
- Newton-Euler recursive algorithm (RNEA)
- Forward dynamics for simulation

The architecture is in place. Implementation progresses as inertia data becomes available.

---

## Validation Strategy

RobotLab validates its mathematical models through analytical verification, numerical consistency checks, automated unit testing, and performance benchmarking.

### Kinematics
- FK output verified to be a valid SE(3) matrix (orthogonal R, det=1) at all tested configurations
- Home configuration EE position matches the sum of link lengths
- DH and PoE models both produce valid SE(3) outputs independently

### Inverse Kinematics
- IK solution verified against FK: `|T(q_sol) - T_target|_pos < 1 cm` on reachable targets
- Clamped solutions always respect joint limits
- DLS damping prevents divergence near singularities

### Jacobian
- First column angular component verified against known screw axis at q=0
- All Jacobian entries verified finite
- `kinematics/jacobian_validation.py` provides automated central-difference comparison over N random configurations with pass/fail output

### Workspace
- All sampled EE positions verified to lie within maximum arm reach
- Manipulability is non-negative at all tested configurations

### Software
- 19 automated unit tests via `pytest`
- Benchmark suite measures and records per-operation timing
- CI runs tests on every push (GitHub Actions)

---

## Citation

If you use RobotLab in academic work, please cite:

```
@software{RobotLab,
  title   = {RobotLab: A Modular Research Framework for Serial Manipulator Analysis},
  author  = {Fouad Messaoudi},
  year    = {2026},
  url     = {https://github.com/Messaoudi521/RobotLab}
}
```

---

## License

RobotLab is released under the MIT License.

You are free to use, modify, distribute, and build upon this software, provided that the original copyright notice and license are retained.

See the [LICENSE](LICENSE) file for the complete license text.

---

Developed and maintained by **Fouad Messaoudi**.

If you find RobotLab useful in your research, please consider starring the repository and citing it in your academic publications.
