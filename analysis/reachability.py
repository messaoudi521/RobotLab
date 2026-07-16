import numpy as np
from kinematics.forward import fk_poe


def reachability_fraction(robot, target_points: np.ndarray,
                           num_ik_tries: int = 20,
                           pos_tol: float = 0.01) -> dict:
    """
    Estimate reachability fraction for a set of Cartesian target points
    using random restarts of FK-based proximity (Monte Carlo).

    Parameters
    ----------
    robot          : robot model with .M, .Slist, .q_min, .q_max
    target_points  : (M, 3) array of query points
    num_ik_tries   : random samples used to test each point
    pos_tol        : distance threshold in metres for "reachable"

    Returns
    -------
    dict with keys:
        'fraction'      : float [0, 1]
        'reachable_idx' : list of indices into target_points
    """
    # Build a dense cloud of FK positions first
    n_cloud = 5000
    q_rand  = np.random.uniform(robot.q_min, robot.q_max,
                                size=(n_cloud, robot.n_joints))
    cloud   = np.array([fk_poe(robot.M, robot.Slist, q)[:3, 3] for q in q_rand])

    reachable = []
    for idx, pt in enumerate(target_points):
        dists = np.linalg.norm(cloud - pt, axis=1)
        if dists.min() <= pos_tol:
            reachable.append(idx)

    return {
        "fraction":      len(reachable) / max(len(target_points), 1),
        "reachable_idx": reachable,
        "n_tested":      len(target_points),
        "n_reachable":   len(reachable),
    }
