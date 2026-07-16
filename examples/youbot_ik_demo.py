import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from models.youbot import YouBotArm
from kinematics.numerical_ik import num_ik_poe
from kinematics.forward import fk_poe
from mathlib.so3 import rpy_to_rot

def main():
    print("--- KUKA youBot 5-DOF IK Demo ---")
    robot = YouBotArm()
    # Generate a guaranteed reachable target pose
    q_target = np.array([0.5, 0.3, 0.4, -0.2, 0.1])
    T_target = fk_poe(robot.M, robot.Slist, q_target)
    
    print("Target Pose Matrix:")
    print(np.round(T_target, 3))
    
    # Solve IK from home configuration
    q_start = np.zeros(robot.n_joints)
    
    print("\nSolving Damped Least Squares IK...")
    q_sol, success = num_ik_poe(robot.Slist, robot.M, T_target, q_start, eomg=0.01, ev=0.001)
    
    if success:
        # Clamp to joint limits
        q_sol_clamped = robot.clamp(q_sol)
        
        print("\nSolution Found:")
        print(f"  q = {np.round(q_sol_clamped, 4)} rad")
        
        # Verify
        T_verify = fk_poe(robot.M, robot.Slist, q_sol_clamped)
        pos_error = np.linalg.norm(T_verify[:3, 3] - T_target[:3, 3])
        print(f"\nVerification Position Error: {pos_error:.6e} m")
    else:
        print("\nIK Failed to converge within tolerance.")

if __name__ == "__main__":
    main()
