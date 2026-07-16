"""
Convenience re-exports and higher-level transform helpers.
"""
import numpy as np
from mathlib.so3 import rpy_to_rot, rot_to_rpy
from mathlib.se3 import exp_se3, log_se3, adjoint, inv_transform

def pose_from_rpy(x, y, z, roll, pitch, yaw):
    """Build a 4×4 SE(3) pose from position + Roll-Pitch-Yaw."""
    T = np.eye(4)
    T[:3, :3] = rpy_to_rot(roll, pitch, yaw)
    T[:3, 3]  = [x, y, z]
    return T

def pose_to_rpy(T):
    """Decompose 4×4 SE(3) → (x, y, z, roll, pitch, yaw)."""
    p = T[:3, 3]
    r, p2, y = rot_to_rpy(T[:3, :3])
    return (*p, r, p2, y)

def distance_between(T1, T2):
    """Euclidean distance between two end-effector positions."""
    return np.linalg.norm(T1[:3, 3] - T2[:3, 3])
