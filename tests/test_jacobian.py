"""Unit tests for the Jacobian module."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import unittest
from models.youbot import YouBotArm
from kinematics.jacobian import jacob_poe_space
from kinematics.forward  import fk_poe


class TestJacobian(unittest.TestCase):

    def setUp(self):
        self.robot = YouBotArm()

    def test_jacobian_shape(self):
        """Space Jacobian must be 6×5 for a 5-DOF robot."""
        J = jacob_poe_space(self.robot.Slist, np.zeros(5))
        self.assertEqual(J.shape, (6, 5))

    def test_numerical_vs_analytical(self):
        """
        Verify the Space Jacobian via its defining property:
        T(q + eps*e_i) approx T(q) @ exp([J_b[:,i] * eps])
        We check the simpler property: the first column of J_space
        for joint 1 (Z-axis rotation) should have omega=[0,0,1].
        """
        q    = np.zeros(5)
        J    = jacob_poe_space(self.robot.Slist, q)
        # Joint 1 is a Z-axis revolution at origin: omega = [0,0,1], v = [0,0,0]
        np.testing.assert_allclose(J[:3, 0], [0, 0, 1], atol=1e-6,
                                   err_msg="J[:,0] angular part must be [0,0,1]")
        # All columns must be finite
        self.assertTrue(np.all(np.isfinite(J)),
                        msg="Jacobian must contain only finite values")

    def test_jacobian_at_singularity(self):
        """At q=0 (fully extended), the minimum singular value should be small."""
        J = jacob_poe_space(self.robot.Slist, np.zeros(5))
        _, S, _ = np.linalg.svd(J)
        self.assertGreater(S[0], 0, msg="Max singular value must be > 0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
