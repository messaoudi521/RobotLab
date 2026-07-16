import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import unittest
from models.scara4d import Scara4D
from kinematics.forward import fk_poe
from kinematics.jacobian import jacob_poe_space


class TestScara4D(unittest.TestCase):

    def setUp(self):
        self.robot = Scara4D()
        self.q_home = np.zeros(4)

    def test_robot_dof_and_types(self):
        self.assertEqual(self.robot.n_joints, 4)
        self.assertEqual(self.robot.joint_types, ['R', 'R', 'P', 'R'])

    def test_prismatic_joint_action(self):
        """Moving the prismatic joint (q3) should purely translate the Z axis down."""
        T_home = fk_poe(self.robot.M, self.robot.Slist, self.q_home)
        
        q_test = np.array([0.0, 0.0, 0.1, 0.0])
        T_test = fk_poe(self.robot.M, self.robot.Slist, q_test)
        
        # Z position should decrease by 0.1
        self.assertAlmostEqual(T_test[2, 3], T_home[2, 3] - 0.1, places=6)
        
        # X and Y position should remain unchanged
        self.assertAlmostEqual(T_test[0, 3], T_home[0, 3], places=6)
        self.assertAlmostEqual(T_test[1, 3], T_home[1, 3], places=6)
        
        # Orientation should remain identical
        np.testing.assert_allclose(T_test[:3, :3], T_home[:3, :3], atol=1e-6)

    def test_jacobian_shape(self):
        J = jacob_poe_space(self.robot.Slist, self.q_home)
        self.assertEqual(J.shape, (6, 4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
