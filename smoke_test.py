import sys
sys.path.insert(0, '.')
import numpy as np
from utils.logger import log
from models.youbot import YouBotArm
from models.planar3r import Planar3R
from models.scara4d import Scara4D
from kinematics.forward import fk_poe
from kinematics.jacobian import jacob_poe_space
from analysis.reports import AnalysisReport
from analysis.benchmark import BenchmarkSuite

robots = [Planar3R(), Scara4D(), YouBotArm()]

for robot in robots:
    print(f"--- Testing {robot.name} ---")
    q0 = np.zeros(robot.n_joints)
    
    T = fk_poe(robot.M, robot.Slist, q0)
    print("Home EE Position:", np.round(T[:3, 3], 4))

    J = jacob_poe_space(robot.Slist, q0)
    print("Jacobian shape:", J.shape)

    suite = BenchmarkSuite(robot)
    r = suite.bench_fk(n=100)
    print("FK 100x: %s ms/eval" % round(r["per_eval_ms"], 3))

print("")
print("ALL IMPORTS OK -- RobotLab demo is healthy.")
