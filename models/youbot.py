"""
KUKA youBot 5-DOF arm — concrete RobotModel.
All physical constants come from the manufacturer datasheet.
"""
import numpy as np
from models.robot_model import RobotModel
from mathlib.so3 import skew


class YouBotArm(RobotModel):
    """
    KUKA youBot 5-DOF serial arm.

    DH / PoE parameters derived from the manufacturer datasheets.
    Link lengths (metres):
        L1 = 0.147   Base column height to shoulder pivot
        L2 = 0.155   Shoulder to elbow
        L3 = 0.135   Elbow to wrist
        L4 = 0.081   Wrist to flange
        L5 = 0.137   Flange to gripper tip
    """

    # ── factory / reset ────────────────────────────────────────────────────────

    def __init__(self):
        super().__init__("KUKA youBot 5-DOF Manipulator Arm")
        self._lengths  = [0.147, 0.155, 0.135, 0.081, 0.137]
        self._q_min    = np.array([-2.95, -1.13, -2.64, -1.79, -2.92])
        self._q_max    = np.array([ 2.95,  1.57,  2.55,  1.79,  2.92])
        self._rebuild()

    def _rebuild(self):
        L1, L2, L3, L4, L5 = self._lengths
        # home configuration: arm pointing straight up along +Z
        self._home_T = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, L1 + L2 + L3 + L4 + L5],
            [0, 0, 0, 1],
        ], dtype=float)
        # screw axes in the space frame at q=0
        joint_origins = [
            np.zeros(3),
            np.array([0., 0., L1]),
            np.array([0., 0., L1 + L2]),
            np.array([0., 0., L1 + L2 + L3]),
            np.array([0., 0., L1 + L2 + L3 + L4]),
        ]
        axes = [
            np.array([0., 0., 1.]),   # j1  Z
            np.array([0., 1., 0.]),   # j2  Y
            np.array([0., 1., 0.]),   # j3  Y
            np.array([0., 1., 0.]),   # j4  Y
            np.array([0., 0., 1.]),   # j5  Z
        ]
        cols = []
        for w, p in zip(axes, joint_origins):
            v = -np.cross(w, p)
            cols.append(np.concatenate([w, v]))
        self._Slist = np.column_stack(cols)   # 6 × 5
        self._joint_origins = np.array(joint_origins)  # (5, 3)

    # ── RobotModel interface ──────────────────────────────────────────────────

    @property
    def n_joints(self): return 5

    @property
    def joint_types(self): return ['R', 'R', 'R', 'R', 'R']

    @property
    def q_min(self):    return self._q_min.copy()

    @property
    def q_max(self):    return self._q_max.copy()

    @property
    def link_lengths(self): return list(self._lengths)

    @property
    def home_T(self):   return self._home_T.copy()

    @property
    def Slist(self):    return self._Slist.copy()

    @property
    def joint_positions_home(self): return self._joint_origins.copy()

    # ── convenience properties (used by plotters / DH tables) ─────────────────

    @property
    def L1(self): return self._lengths[0]
    @property
    def L2(self): return self._lengths[1]
    @property
    def L3(self): return self._lengths[2]
    @property
    def L4(self): return self._lengths[3]
    @property
    def L5(self): return self._lengths[4]

    # Kept for backward compat with existing FK modules
    @property
    def M(self):  return self._home_T.copy()

    def update_params(self, lengths, q_min, q_max):
        self._lengths = list(lengths)
        self._q_min   = np.array(q_min)
        self._q_max   = np.array(q_max)
        self._rebuild()

    # ── DH tables (used by forward.py) ───────────────────────────────────────

    def dh_table(self, q):
        """Returns N×4 array [a, alpha, d, theta] for standard DH."""
        return np.array([
            [0,       -np.pi/2, self.L1,           q[0]],
            [self.L2,  0,       0,                  q[1] - np.pi/2],
            [self.L3,  0,       0,                  q[2]],
            [0,        np.pi/2, 0,                  q[3] - np.pi/2],
            [0,        0,       self.L4 + self.L5,  q[4]],
        ])

    def mdh_table(self, q):
        """Returns N×4 array [a, alpha, d, theta] for Modified DH."""
        return np.array([
            [0,       0,        self.L1,            q[0]],
            [0,      -np.pi/2,  0,                  q[1] - np.pi/2],
            [self.L2, 0,        0,                  q[2]],
            [self.L3, 0,        0,                  q[3] - np.pi/2],
            [0,        np.pi/2, self.L4 + self.L5,  q[4]],
        ])
