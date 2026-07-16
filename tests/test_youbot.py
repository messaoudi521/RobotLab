import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import unittest
from models.youbot import YouBotArm
from kinematics.forward import fk_poe
from kinematics.jacobian import jacob_poe_space


class TestYouBot(unittest.TestCase):

    def setUp(self):
        self.robot = YouBotArm()
        self.q_home = np.zeros(5)

    def test_robot_dof_and_types(self):
        self.assertEqual(self.robot.n_joints, 5)
        self.assertEqual(self.robot.joint_types, ['R', 'R', 'R', 'R', 'R'])

    def test_reach(self):
        """At home configuration, Z should equal the sum of link lengths."""
        T_home = fk_poe(self.robot.M, self.robot.Slist, self.q_home)
        max_reach = sum(self.robot.link_lengths)
        self.assertAlmostEqual(T_home[2, 3], max_reach, places=6)

    def test_jacobian_shape(self):
        J = jacob_poe_space(self.robot.Slist, self.q_home)
        self.assertEqual(J.shape, (6, 5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
