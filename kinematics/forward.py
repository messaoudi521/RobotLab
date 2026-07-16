import numpy as np
from .screw_theory import VecTose3, MatrixExp6

def dh_transform(a, alpha, d, theta):
    """Computes the homogeneous transformation matrix from DH parameters."""
    return np.array([
        [np.cos(theta), -np.sin(theta)*np.cos(alpha),  np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
        [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
        [0,              np.sin(alpha),                np.cos(alpha),               d],
        [0,              0,                            0,                           1]
    ])

def mdh_transform(a, alpha, d, theta):
    """Computes the homogeneous transformation matrix from Modified DH parameters."""
    return np.array([
        [np.cos(theta),             -np.sin(theta),             0,             a],
        [np.sin(theta)*np.cos(alpha), np.cos(theta)*np.cos(alpha), -np.sin(alpha), -d*np.sin(alpha)],
        [np.sin(theta)*np.sin(alpha), np.cos(theta)*np.sin(alpha),  np.cos(alpha),  d*np.cos(alpha)],
        [0,                         0,                         0,             1]
    ])

def fk_dh(dh_table):
    """Forward kinematics using standard DH parameters."""
    T = np.eye(4)
    for row in dh_table:
        a, alpha, d, theta = row
        T = np.dot(T, dh_transform(a, alpha, d, theta))
    return T

def fk_mdh(mdh_table):
    """Forward kinematics using modified DH parameters."""
    T = np.eye(4)
    for row in mdh_table:
        a, alpha, d, theta = row
        T = np.dot(T, mdh_transform(a, alpha, d, theta))
    return T

def fk_poe(M, Slist, thetalist):
    """Forward kinematics using Product of Exponentials (Space frame)."""
    T = np.array(M)
    for i in range(len(thetalist) - 1, -1, -1):
        T = np.dot(MatrixExp6(VecTose3(Slist[:, i] * thetalist[i])), T)
    return T
