import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from models.scara4d import Scara4D
from kinematics.forward import fk_poe
from kinematics.numerical_ik import num_ik_poe
from trajectory.cubic import cubic_trajectory

def print_pose(name, T):
    print(f"{name}:")
    print(f"  Pos: {np.round(T[:3, 3], 3)}")

def main():
    print("--- SCARA 4-DOF Pick and Place Demo ---")
    robot = Scara4D()
    
    # 1. Define pick and place targets
    pick_pos = np.array([0.4, 0.2, 0.15])
    place_pos = np.array([-0.2, 0.4, 0.15])
    
    # Orientation: End-effector pointing straight down
    # For this SCARA, the home orientation already points the tool down
    target_orient = robot.home_T[:3, :3]
    
    T_pick = np.eye(4)
    T_pick[:3, :3] = target_orient
    T_pick[:3, 3] = pick_pos
    
    T_place = np.eye(4)
    T_place[:3, :3] = target_orient
    T_place[:3, 3] = place_pos
    
    print_pose("Pick Target", T_pick)
    print_pose("Place Target", T_place)
    
    # 2. Solve IK
    print("\nSolving IK...")
    q_start = np.zeros(robot.n_joints)
    
    q_pick, ok_pick = num_ik_poe(robot.Slist, robot.M, T_pick, q_start, eomg=0.01, ev=0.001)
    q_place, ok_place = num_ik_poe(robot.Slist, robot.M, T_place, q_start, eomg=0.01, ev=0.001)
    
    if ok_pick and ok_place:
        print("IK Solved successfully!")
        print(f"  q_pick:  {np.round(q_pick, 3)}")
        print(f"  q_place: {np.round(q_place, 3)}")
    else:
        print("IK Failed. Targets might be out of reach.")
        return
        
    # 3. Generate Trajectory
    print("\nGenerating trajectory...")
    traj, t = cubic_trajectory(q_pick, q_place, tf=2.0, num_points=20)
    
    print("\nTrajectory Waypoints (first 5):")
    for i in range(5):
        T_way = fk_poe(robot.M, robot.Slist, traj[i])
        print(f" t={t[i]:.1f}s -> Pos: {np.round(T_way[:3, 3], 3)}")
        
    print("\nDone.")

if __name__ == "__main__":
    main()
