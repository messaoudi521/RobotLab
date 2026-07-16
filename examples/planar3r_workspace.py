import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from models.planar3r import Planar3R
from analysis.workspace import generate_workspace_data

def main():
    print("--- Planar 3R Workspace Example ---")
    robot = Planar3R()
    
    # Generate 10000 random configurations
    print(f"Sampling workspace for {robot.name}...")
    points, manip, _ = generate_workspace_data(robot, num_samples=10000)
    
    # Plot the XY plane
    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(points[:, 0], points[:, 1], c=manip, cmap='viridis', s=1)
    plt.colorbar(scatter, label='Manipulability Index (Yoshikawa)')
    
    # Draw maximum reach circle
    max_reach = sum(robot.link_lengths)
    circle = plt.Circle((0, 0), max_reach, color='r', fill=False, linestyle='--', label='Max Reach')
    plt.gca().add_patch(circle)
    
    plt.title(f"Reachable Workspace - {robot.name}")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.axis('equal')
    plt.legend()
    plt.grid(True)
    
    print("Close the plot to exit.")
    plt.show()

if __name__ == "__main__":
    main()
