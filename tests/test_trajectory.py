"""Unit tests for trajectory generators."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import unittest
from trajectory.cubic   import cubic_trajectory
from trajectory.quintic import quintic_trajectory


class TestTrajectory(unittest.TestCase):

    def setUp(self):
        self.q0 = np.zeros(5)
        self.qf = np.array([1.0, 0.5, -0.5, 0.3, -1.0])
        self.tf = 2.0
        self.N  = 50

    def _check_trajectory(self, traj, t_arr):
        self.assertEqual(traj.shape, (self.N, 5))
        self.assertEqual(len(t_arr), self.N)

    def test_cubic_shape(self):
        traj, t = cubic_trajectory(self.q0, self.qf, self.tf, self.N)
        self._check_trajectory(traj, t)

    def test_cubic_boundary_conditions(self):
        """Cubic trajectory must start at q0 and end at qf."""
        traj, _ = cubic_trajectory(self.q0, self.qf, self.tf, self.N)
        np.testing.assert_allclose(traj[0],  self.q0, atol=1e-8)
        np.testing.assert_allclose(traj[-1], self.qf, atol=1e-5)

    def test_quintic_shape(self):
        traj, t = quintic_trajectory(self.q0, self.qf, self.tf, self.N)
        self._check_trajectory(traj, t)

    def test_quintic_boundary_conditions(self):
        traj, _ = quintic_trajectory(self.q0, self.qf, self.tf, self.N)
        np.testing.assert_allclose(traj[0],  self.q0, atol=1e-8)
        np.testing.assert_allclose(traj[-1], self.qf, atol=1e-5)

    def test_time_array_is_monotonic(self):
        _, t = cubic_trajectory(self.q0, self.qf, self.tf, self.N)
        self.assertTrue(np.all(np.diff(t) > 0), msg="Time array must be strictly increasing")

    def test_single_point_trajectory(self):
        """A 1-step trajectory should just return q0."""
        traj, _ = cubic_trajectory(self.q0, self.q0, self.tf, 1)
        np.testing.assert_allclose(traj[0], self.q0, atol=1e-8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
