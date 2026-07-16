import numpy as np
from models.robot_model import RobotModel


class Planar3R(RobotModel):
    """
    3-DOF Planar Robot (R-R-R).
    Moves entirely in the XY plane.
    Useful for textbook examples, null-space visualization, and basic validation.
    """

    def __init__(self):
        super().__init__("Planar 3R (Educational)")
        # Default link lengths (meters)
        self._lengths = [0.5, 0.4, 0.3]
        # Joint limits
        self._q_min = np.array([-np.pi, -np.pi, -np.pi])
        self._q_max = np.array([ np.pi,  np.pi,  np.pi])
        self._rebuild()

    def _rebuild(self):
        L1, L2, L3 = self._lengths

        # Home configuration (fully extended along X axis)
        self._home_T = np.array([
            [1, 0, 0, L1 + L2 + L3],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=float)

        # Joint positions in space frame at home configuration
        joint_origins = [
            np.array([0, 0, 0]),
            np.array([L1, 0, 0]),
            np.array([L1 + L2, 0, 0]),
        ]

        # All rotation axes point along Z (out of the XY plane)
        axes = [
            np.array([0., 0., 1.]),
            np.array([0., 0., 1.]),
            np.array([0., 0., 1.]),
        ]

        cols = []
        for w, p in zip(axes, joint_origins):
            v = -np.cross(w, p)
            cols.append(np.concatenate([w, v]))
        self._Slist = np.column_stack(cols)
        self._joint_origins = np.array(joint_origins)  # (3, 3)

    # ── RobotModel interface ──────────────────────────────────────────────────

    @property
    def n_joints(self): return 3

    @property
    def joint_types(self): return ['R', 'R', 'R']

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
    def display_mount(self):
        # Cosmetic only (see RobotModel.display_mount docstring). This
        # robot's kinematics deliberately live in the XY plane -- that's
        # what makes it a clean textbook/validation reference -- which
        # renders flat-on-the-ground in a Z-up 3D scene. Rotate -90 deg
        # about Y for display only, mapping native (x, y, 0) -> (0, y, x),
        # so it appears as an upright arm extending along +Z at home.
        # Slist / home_T / dh_table / mdh_table are untouched.
        return np.array([
            [0.,  0., -1.],
            [0.,  1.,  0.],
            [1.,  0.,  0.],
        ])

    @property
    def M(self): return self._home_T.copy()

    def update_params(self, lengths, q_min, q_max):
        self._lengths = list(lengths)
        self._q_min = np.array(q_min)
        self._q_max = np.array(q_max)
        self._rebuild()

    # ── DH tables ────────────────────────────────────────────────────────────

    def dh_table(self, q):
        L1, L2, L3 = self._lengths
        return np.array([
            [L1, 0, 0, q[0]],
            [L2, 0, 0, q[1]],
            [L3, 0, 0, q[2]],
        ])

    def mdh_table(self, q):
        L1, L2, L3 = self._lengths
        return np.array([
            [0,  0, 0, q[0]],
            [L1, 0, 0, q[1]],
            [L2, 0, 0, q[2]],
        ])
