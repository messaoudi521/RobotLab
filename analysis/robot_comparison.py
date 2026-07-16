import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from models.planar3r import Planar3R
from models.scara4d import Scara4D
from models.youbot import YouBotArm
from analysis.workspace import generate_workspace_data

def main():
    robots = [Planar3R(), Scara4D(), YouBotArm()]
    n_samples = 5000
    
    print("================================================================")
    print(" RobotLab | Multi-Robot Workspace Comparison")
    print("================================================================")
    print(f"{'Robot':<25} | {'DOF':<5} | {'Median Manipulability':<22}")
    print("-" * 64)
    
    for robot in robots:
        # Generate workspace samples
        pts, manip, min_sv = generate_workspace_data(robot, num_samples=n_samples)
        
        # Calculate statistics
        med_manip = np.median(manip)
        
        print(f"{robot.name:<25} | {robot.n_joints:<5} | {med_manip:<22.4f}")
        
    print("================================================================")
    print(f"* Evaluated over {n_samples} random reachable configurations.")

if __name__ == "__main__":
    main()
