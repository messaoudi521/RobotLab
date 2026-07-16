import numpy as np

class PoEModel:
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
        
        self.setup_poe()
        
    def setup_poe(self):
        # Home configuration matrix (robot straight up along Z)
        self.M = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, self.L1 + self.L2 + self.L3 + self.L4 + self.L5],
            [0, 0, 0, 1]
        ])
        
        # Screw axes in base frame when q = 0
        w1 = np.array([0, 0, 1])
        p1 = np.array([0, 0, 0])
        
        w2 = np.array([0, 1, 0])
        p2 = np.array([0, 0, self.L1])
        
        w3 = np.array([0, 1, 0])
        p3 = np.array([0, 0, self.L1 + self.L2])
        
        w4 = np.array([0, 1, 0])
        p4 = np.array([0, 0, self.L1 + self.L2 + self.L3])
        
        w5 = np.array([0, 0, 1])
        p5 = np.array([0, 0, self.L1 + self.L2 + self.L3 + self.L4])
        
        axes = [(w1, p1), (w2, p2), (w3, p3), (w4, p4), (w5, p5)]
        
        self.Slist = []
        for w, p in axes:
            v = -np.cross(w, p)
            self.Slist.append(np.concatenate((w, v)))
        
        self.Slist = np.array(self.Slist).T # 6x5 matrix

    def update_params(self, lengths, q_min, q_max):
        self.L1, self.L2, self.L3, self.L4, self.L5 = lengths
        self.q_min = np.array(q_min)
        self.q_max = np.array(q_max)
        self.setup_poe()
