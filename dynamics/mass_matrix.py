"""
Mass / Inertia matrix  M(q)  —  STATUS: ○ Planned.

The mass matrix satisfies:  τ = M(q)q̈ + C(q,q̇)q̇ + g(q)

Full implementation requires per-link mass and inertia tensors,
which are not yet available for the youBot.
"""
import numpy as np


def mass_matrix(robot, q: np.ndarray) -> np.ndarray:
    """
    (Stub) Returns a diagonal approximation of M(q).
    Replace with Euler-Lagrange or RNEA once inertia data is available.
    """
    # Uniform diagonal with approximate link masses
    link_masses = [0.5, 0.4, 0.3, 0.2, 0.1]   # kg — estimated
    M = np.diag(link_masses)
    return M
