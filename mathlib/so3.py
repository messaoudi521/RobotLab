import numpy as np

# ── Rotation matrix exponential (Rodrigues' formula) ─────────────────────────

def skew(w):
    """3-vector → 3×3 skew-symmetric matrix."""
    return np.array([[    0, -w[2],  w[1]],
                     [ w[2],     0, -w[0]],
                     [-w[1],  w[0],     0]])

def unskew(S):
    """3×3 skew-symmetric → 3-vector."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])

def exp_so3(omega_hat):
    """Matrix exponential of an so(3) element (skew-symmetric 3×3)."""
    theta = np.linalg.norm(unskew(omega_hat))
    if theta < 1e-8:
        return np.eye(3)
    omg = omega_hat / theta
    return np.eye(3) + np.sin(theta) * omg + (1 - np.cos(theta)) * (omg @ omg)

def log_so3(R):
    """Matrix logarithm of a rotation matrix → so(3)."""
    val = (np.trace(R) - 1) / 2.0
    val = np.clip(val, -1.0, 1.0)
    if val >= 1.0:
        return np.zeros((3, 3))
    if val <= -1.0:
        # π rotation case
        if not np.isclose(1 + R[2, 2], 0):
            w = np.array([R[0, 2], R[1, 2], 1 + R[2, 2]]) / np.sqrt(2 * (1 + R[2, 2]))
        elif not np.isclose(1 + R[1, 1], 0):
            w = np.array([R[0, 1], 1 + R[1, 1], R[2, 1]]) / np.sqrt(2 * (1 + R[1, 1]))
        else:
            w = np.array([1 + R[0, 0], R[1, 0], R[2, 0]]) / np.sqrt(2 * (1 + R[0, 0]))
        return skew(np.pi * w)
    theta = np.arccos(val)
    return theta / (2 * np.sin(theta)) * (R - R.T)

def rpy_to_rot(roll, pitch, yaw):
    """Roll-Pitch-Yaw → 3×3 rotation matrix (ZYX convention)."""
    Rz = exp_so3(skew(np.array([0.0, 0.0, yaw])))
    Ry = exp_so3(skew(np.array([0.0, pitch, 0.0])))
    Rx = exp_so3(skew(np.array([roll, 0.0, 0.0])))
    return Rz @ Ry @ Rx

def rot_to_rpy(R):
    """3×3 rotation matrix → (roll, pitch, yaw) in radians."""
    pitch = np.arctan2(-R[2, 0], np.sqrt(R[0, 0]**2 + R[1, 0]**2))
    yaw   = np.arctan2(R[1, 0], R[0, 0])
    roll  = np.arctan2(R[2, 1], R[2, 2])
    return roll, pitch, yaw
