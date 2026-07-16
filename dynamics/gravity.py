"""
Gravity vector  g(q)  —  STATUS: ○ Planned.
"""
import numpy as np
from kinematics.jacobian import jacob_poe_space

G_WORLD = np.array([0.0, 0.0, -9.81])   # m/s²


def gravity_vector(robot, q: np.ndarray,
                   link_masses: list | None = None) -> np.ndarray:
    """
    (Stub) Approximates g(q) = Σ mᵢ Jᵥᵢᵀ g using the end-effector Jacobian.
    A full implementation would sum over each link's CoM Jacobian.
    """
    if link_masses is None:
        link_masses = [0.5, 0.4, 0.3, 0.2, 0.1]
    J  = jacob_poe_space(robot.Slist, q)
    Jv = J[:3, :]   # linear velocity part
    g  = np.zeros(robot.n_joints)
    for m in link_masses:
        g += m * (Jv.T @ G_WORLD)
    return g
