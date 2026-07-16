import numpy as np

class MDHModel:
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
        
    def get_mdh_table(self, q):
        # returns Nx4 array: [a, alpha, d, theta]
        # Modified DH: RotX(alpha_i-1) * TransX(a_i-1) * RotZ(theta_i) * TransZ(d_i)
        # Equivalent to the DH straight up home position
        # Frame 0 to Frame 1: RotX(0)*TransX(0)*RotZ(q[0])*TransZ(L1) 
        # Frame 1 to Frame 2: RotX(-pi/2)*TransX(0)*RotZ(q[1] - pi/2)*TransZ(0) 
        # Frame 2 to Frame 3: RotX(0)*TransX(L2)*RotZ(q[2])*TransZ(0)
        # Frame 3 to Frame 4: RotX(0)*TransX(L3)*RotZ(q[3] - pi/2)*TransZ(0)
        # Frame 4 to Frame 5: RotX(pi/2)*TransX(0)*RotZ(q[4])*TransZ(L4+L5)
        return np.array([
            [0, 0, self.L1, q[0]],
            [0, -np.pi/2, 0, q[1] - np.pi/2],
            [self.L2, 0, 0, q[2]],
            [self.L3, 0, 0, q[3] - np.pi/2],
            [0, np.pi/2, self.L4 + self.L5, q[4]]
        ])

    def update_params(self, lengths, q_min, q_max):
        self.L1, self.L2, self.L3, self.L4, self.L5 = lengths
        self.q_min = np.array(q_min)
        self.q_max = np.array(q_max)
