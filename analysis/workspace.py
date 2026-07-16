import numpy as np
from kinematics.forward  import fk_poe
from kinematics.jacobian import jacob_poe_space
from analysis.dexterity  import manipulability_index


def generate_workspace_data(robot, num_samples: int = 8000):
    """
    Monte Carlo workspace sampling.

    Parameters
    ----------
    robot       : any model with .M / .Slist / .q_min / .q_max
    num_samples : int

    Returns
    -------
    points      : (N, 3)  end-effector positions
    manip_vals  : (N,)    Yoshikawa manipulability index
    min_sv_vals : (N,)    minimum Jacobian singular value
    """
    q_rand = np.random.uniform(robot.q_min, robot.q_max, size=(num_samples, robot.n_joints))
    points      = np.zeros((num_samples, 3))
    manip_vals  = np.zeros(num_samples)
    min_sv_vals = np.zeros(num_samples)

    for i, q in enumerate(q_rand):
        T               = fk_poe(robot.M, robot.Slist, q)
        points[i]       = T[:3, 3]
        J               = jacob_poe_space(robot.Slist, q)
        _, S, _         = np.linalg.svd(J)
        manip_vals[i]   = np.prod(S[S > 1e-8])
        min_sv_vals[i]  = S[-1]

    return points, manip_vals, min_sv_vals
