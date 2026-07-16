import numpy as np
from mathlib.so3 import skew, unskew, exp_so3, log_so3

# ── SE(3) primitives ──────────────────────────────────────────────────────────

def vec_to_se3(V):
    """6-vector [ω, v] → 4×4 se(3) matrix."""
    return np.r_[np.c_[skew(V[:3]), V[3:]], np.zeros((1, 4))]

def se3_to_vec(mat):
    """4×4 se(3) → 6-vector [ω, v]."""
    return np.r_[unskew(mat[:3, :3]), mat[:3, 3]]

def exp_se3(se3mat):
    """Matrix exponential of se(3) → SE(3) (4×4 homogeneous)."""
    omega_hat = se3mat[:3, :3]
    v         = se3mat[:3, 3]
    theta     = np.linalg.norm(unskew(omega_hat))
    if theta < 1e-8:
        return np.r_[np.c_[np.eye(3), v], [[0, 0, 0, 1]]]
    R = exp_so3(omega_hat)
    omg   = omega_hat / theta
    G     = np.eye(3) * theta + (1 - np.cos(theta)) * omg + (theta - np.sin(theta)) * (omg @ omg)
    p     = G @ v / theta
    return np.r_[np.c_[R, p], [[0, 0, 0, 1]]]

def log_se3(T):
    """Matrix logarithm of SE(3) → se(3) (4×4)."""
    R = T[:3, :3]
    p = T[:3, 3]
    omega_hat = log_so3(R)
    if np.allclose(omega_hat, 0):
        return np.r_[np.c_[np.zeros((3, 3)), p], [[0, 0, 0, 0]]]
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2.0, -1, 1))
    omg   = omega_hat / theta
    Ginv  = (np.eye(3) - 0.5 * omega_hat +
             (1 / theta - 0.5 / np.tan(theta / 2)) * (omg @ omg) / theta)
    v = Ginv @ p
    return np.r_[np.c_[omega_hat, v], [[0, 0, 0, 0]]]

def adjoint(T):
    """Adjoint representation of T ∈ SE(3) → 6×6 matrix."""
    R = T[:3, :3]
    p = T[:3, 3]
    return np.r_[np.c_[R,           np.zeros((3, 3))],
                 np.c_[skew(p) @ R, R]]

def inv_transform(T):
    """Efficient inverse of a homogeneous transformation."""
    R = T[:3, :3]
    p = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3]  = -R.T @ p
    return T_inv
