"""Unit tests for workspace generation and analysis."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import unittest
from models.youbot import YouBotArm
from analysis.workspace   import generate_workspace_data
from analysis.dexterity   import manipulability_index, condition_number
from analysis.singularity import check_singularity
from kinematics.jacobian  import jacob_poe_space


class TestWorkspace(unittest.TestCase):

    def setUp(self):
        self.robot = YouBotArm()

    def test_workspace_output_shapes(self):
        pts, manip, sv = generate_workspace_data(self.robot, num_samples=200)
        self.assertEqual(pts.shape,   (200, 3))
        self.assertEqual(manip.shape, (200,))
        self.assertEqual(sv.shape,    (200,))

    def test_workspace_within_robot_reach(self):
        """All sampled EE positions must be within total arm length."""
        pts, _, _ = generate_workspace_data(self.robot, num_samples=500)
        max_reach = sum(self.robot.link_lengths)
        distances = np.linalg.norm(pts, axis=1)
        self.assertTrue(np.all(distances <= max_reach + 1e-4),
                        msg="Some workspace points exceed maximum reach")

    def test_manipulability_positive(self):
        """Manipulability must be non-negative at all configs."""
        for _ in range(30):
            q = self.robot.random_config()
            J = jacob_poe_space(self.robot.Slist, q)
            m = manipulability_index(J)
            self.assertGreaterEqual(m, 0.0)

    def test_condition_number_types(self):
        J    = jacob_poe_space(self.robot.Slist, np.zeros(5))
        cond = condition_number(J)
        self.assertTrue(np.isfinite(cond) or cond == np.inf)

    def test_singularity_detection_returns_bool(self):
        J = jacob_poe_space(self.robot.Slist, np.zeros(5))
        is_sing, sv_min = check_singularity(J)
        self.assertIsInstance(is_sing, bool)
        self.assertGreaterEqual(sv_min, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
