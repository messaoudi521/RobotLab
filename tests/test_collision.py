import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import unittest

import numpy as np

from analysis.collision import check_basic_collisions, link_points
from models.youbot import YouBotArm


class TestBasicCollision(unittest.TestCase):

    def setUp(self):
        self.robot = YouBotArm()

    def test_home_pose_is_clear(self):
        result = check_basic_collisions(self.robot, np.zeros(self.robot.n_joints))
        self.assertFalse(result.collides)

    def test_link_points_include_base_joints_and_tool(self):
        points = link_points(self.robot, np.zeros(self.robot.n_joints))
        self.assertEqual(points.shape, (self.robot.n_joints + 2, 3))
        self.assertAlmostEqual(points[-1, 2], sum(self.robot.link_lengths), places=6)

    def test_floor_collision_is_detected(self):
        q = np.array([0.0, 1.4, 1.8, 1.5, 0.0])
        result = check_basic_collisions(self.robot, q)
        self.assertTrue(result.collides)


if __name__ == "__main__":
    unittest.main(verbosity=2)
