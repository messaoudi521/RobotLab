import numpy as np
from .screw_theory import Adjoint, MatrixExp6, VecTose3

def jacob_poe_space(Slist, thetalist):
    """
    Computes the Space Jacobian for a serial chain using PoE.
    Slist: 6 x n matrix of screw axes in the space frame when robot is at zero position.
    thetalist: n vector of joint variables.
    """
    Js = np.array(Slist).copy().astype(float)
    T = np.eye(4)
    for i in range(1, len(thetalist)):
        T = np.dot(T, MatrixExp6(VecTose3(Slist[:, i - 1] * thetalist[i - 1])))
        Js[:, i] = np.dot(Adjoint(T), Slist[:, i])
    return Js

def jacob_poe_body(Blist, thetalist):
    """
    Computes the Body Jacobian for a serial chain using PoE.
    """
    Jb = np.array(Blist).copy().astype(float)
    T = np.eye(4)
    for i in range(len(thetalist) - 2, -1, -1):
        T = np.dot(T, MatrixExp6(VecTose3(-Blist[:, i + 1] * thetalist[i + 1])))
        Jb[:, i] = np.dot(Adjoint(T), Blist[:, i])
    return Jb
