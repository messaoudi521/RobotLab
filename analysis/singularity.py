import numpy as np


def check_singularity(J: np.ndarray, tol: float = 1e-2):
    """
    Returns (is_singular, min_singular_value).
    tol : threshold below which σ_min is considered singular.
    """
    _, S, _ = np.linalg.svd(J)
    sv_min  = float(S[-1])
    return sv_min < tol, sv_min


def singularity_measure(J: np.ndarray) -> float:
    """
    Scalar proximity-to-singularity: 0 = fully singular, larger = more dexterous.
    Defined as the minimum singular value of J.
    """
    _, S, _ = np.linalg.svd(J)
    return float(S[-1])
