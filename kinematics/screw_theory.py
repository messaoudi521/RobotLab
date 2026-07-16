import numpy as np

def VecToso3(omg):
    """Converts a 3-vector to an so(3) representation."""
    return np.array([[0, -omg[2], omg[1]],
                     [omg[2], 0, -omg[0]],
                     [-omg[1], omg[0], 0]])

def so3ToVec(so3mat):
    """Converts an so(3) representation to a 3-vector."""
    return np.array([so3mat[2][1], so3mat[0][2], so3mat[1][0]])

def AxisAng3(expc3):
    """Converts a 3-vector of exponential coordinates for rotation into axis-angle form."""
    return (expc3 / np.linalg.norm(expc3), np.linalg.norm(expc3))

def MatrixExp3(so3mat):
    """Computes the matrix exponential of a matrix in so(3)."""
    omgtheta = so3ToVec(so3mat)
    if np.linalg.norm(omgtheta) < 1e-6:
        return np.eye(3)
    else:
        theta = np.linalg.norm(omgtheta)
        omgmat = so3mat / theta
        return np.eye(3) + np.sin(theta) * omgmat + (1 - np.cos(theta)) * np.dot(omgmat, omgmat)

def VecTose3(V):
    """Converts a spatial velocity vector into a 4x4 matrix in se(3)."""
    return np.r_[np.c_[VecToso3(V[:3]), V[3:]], np.zeros((1, 4))]

def MatrixExp6(se3mat):
    """Computes the matrix exponential of a se(3) representation of exponential coordinates."""
    se3mat = np.array(se3mat)
    omgtheta = so3ToVec(se3mat[0:3, 0:3])
    if np.linalg.norm(omgtheta) < 1e-6:
        return np.r_[np.c_[np.eye(3), se3mat[0:3, 3]], np.array([[0, 0, 0, 1]])]
    else:
        theta = np.linalg.norm(omgtheta)
        omgmat = se3mat[0:3, 0:3] / theta
        return np.r_[np.c_[MatrixExp3(se3mat[0:3, 0:3]),
                           np.dot(np.eye(3) * theta + (1 - np.cos(theta)) * omgmat +
                                  (theta - np.sin(theta)) * np.dot(omgmat, omgmat),
                                  se3mat[0:3, 3]) / theta],
                     np.array([[0, 0, 0, 1]])]

def Adjoint(T):
    """Computes the adjoint representation of a homogeneous transformation matrix."""
    R = T[0:3, 0:3]
    p = T[0:3, 3]
    return np.r_[np.c_[R, np.zeros((3, 3))],
                 np.c_[np.dot(VecToso3(p), R), R]]
