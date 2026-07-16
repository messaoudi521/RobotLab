import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import unittest
from models.planar3r import Planar3R
from kinematics.forward import fk_poe
from kinematics.jacobian import jacob_poe_space
from kinematics.numerical_ik import num_ik_poe


class TestPlanar3R(unittest.TestCase):

    def setUp(self):
        self.robot = Planar3R()
        self.q_home = np.zeros(3)

    def test_robot_dof_and_types(self):
        self.assertEqual(self.robot.n_joints, 3)
        self.assertEqual(self.robot.joint_types, ['R', 'R', 'R'])

    def test_planar_motion_only(self):
        """Planar robot should only move in the XY plane."""
        # Test 10 random configurations
        for _ in range(10):
            q = self.robot.random_config()
            T = fk_poe(self.robot.M, self.robot.Slist, q)
            # Z should always be 0
            self.assertAlmostEqual(T[2, 3], 0.0, places=6)
            # Orientation should only have rotation around Z (Yaw)
            # This means Z basis vector (column 2) must be [0,0,1]
            np.testing.assert_allclose(T[:3, 2], [0, 0, 1], atol=1e-6)

    def test_jacobian_shape(self):
        J = jacob_poe_space(self.robot.Slist, self.q_home)
        self.assertEqual(J.shape, (6, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
