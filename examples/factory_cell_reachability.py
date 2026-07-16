import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis.collision import check_basic_collisions
from kinematics.numerical_ik import solve_natural_ik
from mathlib.so3 import rpy_to_rot
from models.youbot import YouBotArm


def fixture_targets(center=(0.30, 0.00, 0.30), width=0.16, height=0.12):
    cx, cy, cz = center
    y_offsets = np.linspace(-width / 2.0, width / 2.0, 3)
    z_offsets = np.linspace(-height / 2.0, height / 2.0, 3)
    for y in y_offsets:
        for z in z_offsets:
            yield np.array([cx, cy + y, cz + z], dtype=float)


def target_transform(position):
    T = np.eye(4)
    T[:3, :3] = rpy_to_rot(0.0, 1.57, 0.0)
    T[:3, 3] = position
    return T


def run_demo(save_csv=False):
    robot = YouBotArm()
    q_current = np.zeros(robot.n_joints)
    rows = []

    for idx, point in enumerate(fixture_targets(), start=1):
        q, ok, info = solve_natural_ik(robot, target_transform(point), q_current)
        collision = check_basic_collisions(robot, q)
        safe_reachable = bool(ok and not collision.collides)
        q_current = q if safe_reachable else q_current
        rows.append({
            "target": idx,
            "x": point[0],
            "y": point[1],
            "z": point[2],
            "reachable": safe_reachable,
            "position_error_m": info["position_error"],
            "min_clearance_m": collision.min_clearance,
            "notes": "; ".join(collision.messages),
        })

    reachable = sum(1 for row in rows if row["reachable"])
    total = len(rows)
    print("Factory cell reachability demo")
    print(f"Robot: {robot.name}")
    print(f"Fixture targets: {reachable}/{total} safe reachable")
    print("")
    for row in rows:
        status = "OK" if row["reachable"] else "CHECK"
        print(
            f"{status:5s} target {row['target']:02d}: "
            f"({row['x']:+.3f}, {row['y']:+.3f}, {row['z']:+.3f})  "
            f"err={row['position_error_m']:.4f} m  "
            f"clearance={row['min_clearance_m']:.4f} m"
        )

    if save_csv:
        path = "factory_cell_reachability.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Check a small fixture target grid with natural IK."
    )
    parser.add_argument("--csv", action="store_true", help="save CSV results")
    args = parser.parse_args()
    run_demo(save_csv=args.csv)


if __name__ == "__main__":
    main()
