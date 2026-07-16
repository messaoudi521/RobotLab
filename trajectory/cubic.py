import numpy as np

def cubic_trajectory(q0, qf, tf, num_points):
    """
    Computes a cubic trajectory from q0 to qf in tf time.
    Velocities at start and end are assumed 0.
    """
    t = np.linspace(0, tf, num_points)
    
    a0 = np.array(q0)
    a1 = np.zeros_like(q0)
    a2 = 3.0 * (np.array(qf) - np.array(q0)) / (tf**2)
    a3 = -2.0 * (np.array(qf) - np.array(q0)) / (tf**3)
    
    traj = []
    for ti in t:
        qi = a0 + a1*ti + a2*(ti**2) + a3*(ti**3)
        traj.append(qi)
        
    return np.array(traj), t
