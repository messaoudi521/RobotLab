"""
Inverse dynamics  τ = M(q)q̈ + C(q,q̇)q̇ + g(q)  —  STATUS: ◐ In Progress.
Uses stub sub-modules; results are approximations.
"""
import numpy as np
from dynamics.mass_matrix import mass_matrix
from dynamics.gravity     import gravity_vector
from dynamics.coriolis    import coriolis_matrix


def inverse_dynamics(robot, q: np.ndarray, dq: np.ndarray,
                     ddq: np.ndarray) -> np.ndarray:
    """
    Compute joint torques given motion state.
    τ = M(q)q̈ + C(q,q̇)q̇ + g(q)
    """
    M = mass_matrix(robot, q)
    C = coriolis_matrix(robot, q, dq)
    g = gravity_vector(robot, q)
    return M @ ddq + C @ dq + g
