"""
Coriolis / Centripetal matrix  C(q, q̇)  —  STATUS: ○ Planned.
"""
import numpy as np


def coriolis_matrix(robot, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """
    (Stub) Returns a zero Coriolis matrix.
    Full implementation via Christoffel symbols requires M(q).
    """
    return np.zeros((robot.n_joints, robot.n_joints))
