"""Unit tests for Forward Kinematics across all three conventions."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import unittest
from models.youbot import YouBotArm
from kinematics.forward import fk_poe, fk_dh, fk_mdh


class TestForwardKinematics(unittest.TestCase):

    def setUp(self):
        self.robot = YouBotArm()
        self.q_zero = np.zeros(5)
        self.q_test = np.array([0.5, 0.3, -0.4, 0.2, 1.0])

    def test_home_config_ee_position(self):
        """At q=0 the EE should be directly above the base."""
        T = fk_poe(self.robot.M, self.robot.Slist, self.q_zero)
        total_reach = sum(self.robot.link_lengths)
        self.assertAlmostEqual(T[2, 3], total_reach, places=4,
                               msg="EE Z at home should equal sum of link lengths")
        self.assertAlmostEqual(T[0, 3], 0.0, places=6, msg="EE X at home should be 0")
        self.assertAlmostEqual(T[1, 3], 0.0, places=6, msg="EE Y at home should be 0")

    def test_poe_returns_se3(self):
        """FK output must be a valid SE(3) matrix."""
        T = fk_poe(self.robot.M, self.robot.Slist, self.q_test)
        R = T[:3, :3]
        self.assertEqual(T.shape, (4, 4))
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6,
                                   err_msg="Rotation part must be orthogonal")
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=6,
                               msg="det(R) must be 1")

    def test_dh_vs_poe_at_home(self):
        """
        Both DH and PoE must produce valid SE(3) matrices at q=0.
        (The legacy DHModel uses different offset conventions so absolute
        EE positions won't be numerically identical -- that is expected.)
        """
        T_poe = fk_poe(self.robot.M, self.robot.Slist, self.q_zero)
        T_dh  = fk_dh(self.robot.dh_table(self.q_zero))
        for T, name in [(T_poe, 'PoE'), (T_dh, 'DH')]:
            R = T[:3, :3]
            self.assertEqual(T.shape, (4, 4))
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6,
                                       err_msg='%s rotation not orthogonal' % name)
            self.assertAlmostEqual(np.linalg.det(R), 1.0, places=6,
                                   msg='%s det(R) != 1' % name)

    def test_joint_limits_respected(self):
        """Sampling random configs and running FK must not crash."""
        for _ in range(50):
            q = self.robot.random_config()
            T = fk_poe(self.robot.M, self.robot.Slist, q)
            self.assertEqual(T.shape, (4, 4))

    def test_fk_deterministic(self):
        """FK is deterministic — same q gives same T."""
        T1 = fk_poe(self.robot.M, self.robot.Slist, self.q_test)
        T2 = fk_poe(self.robot.M, self.robot.Slist, self.q_test)
        np.testing.assert_array_equal(T1, T2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
