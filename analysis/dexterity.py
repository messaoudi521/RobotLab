import numpy as np


def manipulability_index(J: np.ndarray) -> float:
    """
    Yoshikawa's manipulability measure.
    For a non-square (6×5) Jacobian: product of all non-zero singular values.
    """
    _, S, _ = np.linalg.svd(J)
    return float(np.prod(S[S > 1e-8]))


def condition_number(J: np.ndarray) -> float:
    """
    Jacobian condition number κ = σ_max / σ_min.
    Returns inf at singularities.
    """
    _, S, _ = np.linalg.svd(J)
    return float(S[0] / S[-1]) if S[-1] > 1e-10 else np.inf


def manipulability_ellipsoid_params(J: np.ndarray):
    """
    Returns (eigenvectors, semi-axes) of the linear velocity ellipsoid.
    Uses the top 3 rows of J (linear velocity part).
    """
    Jv        = J[:3, :]
    JJT       = Jv @ Jv.T
    vals, vecs = np.linalg.eigh(JJT)
    radii     = np.sqrt(np.maximum(vals, 0))
    return vecs, radii
