import numpy as np

class DHModel:
    def __init__(self):
        # KUKA youBot 5-DOF standard link lengths (meters)
        self.L1 = 0.147
        self.L2 = 0.155
        self.L3 = 0.135
        self.L4 = 0.081
        self.L5 = 0.137
        
        # Joint limits in radians
        self.q_min = np.array([-2.95, -1.13, -2.64, -1.79, -2.92])
        self.q_max = np.array([2.95, 1.57, 2.55, 1.79, 2.92])
        self.q_home = np.zeros(5)
        
    def get_dh_table(self, q):
        # returns Nx4 array: [a, alpha, d, theta]
        # Standard DH: RotZ(theta) * TransZ(d) * TransX(a) * RotX(alpha)
        # Using home position straight UP along Z
        return np.array([
            [0, -np.pi/2, self.L1, q[0]],
            [self.L2, 0, 0, q[1] - np.pi/2],
            [self.L3, 0, 0, q[2]],
            [0, np.pi/2, 0, q[3] - np.pi/2],
            [0, 0, self.L4 + self.L5, q[4]]
        ])

    def update_params(self, lengths, q_min, q_max):
        self.L1, self.L2, self.L3, self.L4, self.L5 = lengths
        self.q_min = np.array(q_min)
        self.q_max = np.array(q_max)

