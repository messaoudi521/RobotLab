import numpy as np
from models.robot_model import RobotModel


class Scara4D(RobotModel):
    """
    4-DOF SCARA Robot (R-R-P-R).
    Typical industrial pick-and-place geometry.
    Joints:
      q1: Base rotation (Z)
      q2: Elbow rotation (Z)
      q3: Vertical translation (Z, prismatic)
      q4: Wrist rotation (Z)
    """

    def __init__(self):
        super().__init__("SCARA 4-DOF (Industrial)")
        # Lengths: L1 (base height), L2 (arm 1), L3 (arm 2), L4 (tool offset)
        self._lengths = [0.4, 0.3, 0.25, 0.1]
        
        # Joint limits
        # q1, q2, q4 are in radians. q3 is in meters (prismatic, 0 to 0.2m downward)
        self._q_min = np.array([-np.pi, -np.pi, 0.0, -np.pi])
        self._q_max = np.array([ np.pi,  np.pi, 0.2,  np.pi])
        self._rebuild()

    def _rebuild(self):
        L1, L2, L3, L4 = self._lengths

        # Home configuration: 
        # Arm stretched along X, tool pointing down.
        # Height is L1 - L4 (since tool offset goes down from arm 2)
        self._home_T = np.array([
            [1, 0, 0, L2 + L3],
            [0, 1, 0, 0],
            [0, 0, 1, L1 - L4],
            [0, 0, 0, 1],
        ], dtype=float)

        # Joint positions
        joint_origins = [
            np.array([0, 0, L1]),               # J1
            np.array([L2, 0, L1]),              # J2
            np.array([L2 + L3, 0, L1]),         # J3 (translation along Z)
            np.array([L2 + L3, 0, L1 - L4]),    # J4
        ]

        cols = []
        
        # J1: Revolute around Z
        w1 = np.array([0., 0., 1.])
        v1 = -np.cross(w1, joint_origins[0])
        cols.append(np.concatenate([w1, v1]))

        # J2: Revolute around Z
        w2 = np.array([0., 0., 1.])
        v2 = -np.cross(w2, joint_origins[1])
        cols.append(np.concatenate([w2, v2]))

        # J3: Prismatic along -Z (downward)
        w3 = np.array([0., 0., 0.])
        v3 = np.array([0., 0., -1.])
        cols.append(np.concatenate([w3, v3]))

        # J4: Revolute around Z
        w4 = np.array([0., 0., 1.])
        v4 = -np.cross(w4, joint_origins[3])
        cols.append(np.concatenate([w4, v4]))

        self._Slist = np.column_stack(cols)
        self._joint_origins = np.array(joint_origins)  # (4, 3)

    # ── RobotModel interface ──────────────────────────────────────────────────

    @property
    def n_joints(self): return 4

    @property
    def joint_types(self): return ['R', 'R', 'P', 'R']

    @property
    def q_min(self): return self._q_min.copy()

    @property
    def q_max(self): return self._q_max.copy()

    @property
    def link_lengths(self): return list(self._lengths)

    @property
    def home_T(self): return self._home_T.copy()

    @property
    def Slist(self): return self._Slist.copy()

    @property
    def joint_positions_home(self): return self._joint_origins.copy()

    @property
    def M(self): return self._home_T.copy()

    def update_params(self, lengths, q_min, q_max):
        self._lengths = list(lengths)
        self._q_min = np.array(q_min)
        self._q_max = np.array(q_max)
        self._rebuild()

    # ── DH tables ────────────────────────────────────────────────────────────

    def dh_table(self, q):
        L1, L2, L3, L4 = self._lengths
        return np.array([
            [L2, 0, L1,     q[0]],
            [L3, np.pi, 0,  q[1]],
            [0,  0, q[2],   0],    # prismatic: d = q[2], theta = 0
            [0,  0, L4,     q[3]],
        ])

    def mdh_table(self, q):
        L1, L2, L3, L4 = self._lengths
        return np.array([
            [0,  0, L1,     q[0]],
            [L2, 0, 0,      q[1]],
            [L3, np.pi, q[2], 0],  # prismatic: d = q[2], theta = 0
            [0,  0, L4,     q[3]],
        ])
