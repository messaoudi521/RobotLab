"""Unit tests for Numerical Inverse Kinematics (DLS)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import unittest
from models.youbot import YouBotArm
from kinematics.forward import fk_poe
from kinematics.numerical_ik import num_ik_poe, solve_natural_ik
from mathlib.so3 import rpy_to_rot
from analysis.collision import check_basic_collisions, link_points


class TestInverseKinematics(unittest.TestCase):

    def setUp(self):
        self.robot = YouBotArm()

    def test_ik_reaches_fk_target(self):
        """IK(FK(q)) should recover q within tolerance."""
        for _ in range(10):
            q_true  = self.robot.random_config()
            T_target = fk_poe(self.robot.M, self.robot.Slist, q_true)
            q_init   = np.zeros(5)
            q_sol, ok = num_ik_poe(
                self.robot.Slist, self.robot.M, T_target,
                q_init, eomg=0.01, ev=0.001, max_iter=200)
            T_sol = fk_poe(self.robot.M, self.robot.Slist, q_sol)
            pos_err = np.linalg.norm(T_sol[:3, 3] - T_target[:3, 3])
            self.assertLess(pos_err, 0.01,
                            msg=f"IK position error {pos_err:.4f} m exceeds tolerance")

    def test_ik_returns_tuple(self):
        """num_ik_poe must return (array, bool)."""
        T = fk_poe(self.robot.M, self.robot.Slist, np.zeros(5))
        result = num_ik_poe(self.robot.Slist, self.robot.M, T,
                            np.zeros(5), eomg=0.01, ev=0.001)
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], np.ndarray)
        self.assertIsInstance(result[1], bool)

    def test_ik_solution_within_joint_limits(self):
        """Natural IK solution must respect joint limits."""
        q_target = self.robot.random_config()
        T        = fk_poe(self.robot.M, self.robot.Slist, q_target)
        q_sol, _, _ = solve_natural_ik(self.robot, T, np.zeros(self.robot.n_joints))
        q_clamped = self.robot.clamp(q_sol)
        np.testing.assert_array_equal(q_clamped, q_sol)

    def test_natural_ik_reaches_cartesian_target_safely(self):
        T = np.eye(4)
        T[:3, :3] = rpy_to_rot(0.0, 1.57, 0.0)
        T[:3, 3] = [0.3, 0.0, 0.3]

        q_sol, ok, info = solve_natural_ik(self.robot, T, np.zeros(self.robot.n_joints))
        points = link_points(self.robot, q_sol)

        self.assertTrue(ok)
        self.assertLess(info["position_error"], 0.01)
        self.assertFalse(check_basic_collisions(self.robot, q_sol).collides)
        self.assertGreaterEqual(points[3:, 0].min(), -1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
