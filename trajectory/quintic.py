import numpy as np

def quintic_trajectory(q0, qf, tf, num_points):
    """
    Computes a quintic trajectory from q0 to qf in tf time.
    Velocities and accelerations at start and end are assumed 0.
    """
    t = np.linspace(0, tf, num_points)
    
    a0 = np.array(q0)
    a1 = np.zeros_like(q0)
    a2 = np.zeros_like(q0)
    a3 = 10.0 * (np.array(qf) - np.array(q0)) / (tf**3)
    a4 = -15.0 * (np.array(qf) - np.array(q0)) / (tf**4)
    a5 = 6.0 * (np.array(qf) - np.array(q0)) / (tf**5)
    
    traj = []
    for ti in t:
        qi = a0 + a1*ti + a2*(ti**2) + a3*(ti**3) + a4*(ti**4) + a5*(ti**5)
        traj.append(qi)
        
    return np.array(traj), t
