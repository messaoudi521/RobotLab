"""
Abstract base class for all robot models.
Concrete robots (KUKA youBot, custom arms, etc.) subclass this.
"""
import numpy as np
from abc import ABC, abstractmethod


class RobotModel(ABC):
    """
    Abstract robot model.  Subclasses must supply:
      - n_joints            : int
      - q_min / q_max       : (n,) joint limit arrays
      - link_lengths        : list[float]
      - home_T              : (4,4) SE(3) home configuration
      - Slist               : (6, n) screw axes in the space frame at q=0
      - joint_positions_home: (n, 3) each joint's own axis point at q=0
    """

    def __init__(self, name: str):
        self.name = name

    # ── abstract interface ────────────────────────────────────────────────────

    @property
    @abstractmethod
    def n_joints(self) -> int: ...

    @property
    @abstractmethod
    def joint_types(self) -> list: ...

    @property
    @abstractmethod
    def q_min(self) -> np.ndarray: ...

    @property
    @abstractmethod
    def q_max(self) -> np.ndarray: ...

    @property
    @abstractmethod
    def link_lengths(self) -> list: ...

    @property
    @abstractmethod
    def home_T(self) -> np.ndarray: ...

    @property
    @abstractmethod
    def Slist(self) -> np.ndarray: ...

    @property
    @abstractmethod
    def joint_positions_home(self) -> np.ndarray:
        """
        (n_joints, 3): the position of each joint's own axis/reference point
        in the home (q=0) configuration, expressed in the base frame.

        This can't be derived from Slist alone -- a screw axis only fixes a
        *line* in space (a direction plus one point on it, up to translation
        along the axis), not a specific physical location. Two robots can
        share the same Slist column while their actual joint sits at
        different heights along that line (e.g. a base-mounted joint whose
        axis coincides with the world Z-axis vs. one raised on a column).
        Each concrete robot must supply this explicitly.

        Used by Robot3DPlotter to draw the skeleton and coordinate frames
        for a robot with an arbitrary number of joints.
        """
        ...

    # ── shared helpers ────────────────────────────────────────────────────────

    @abstractmethod
    def update_params(self, lengths, q_min, q_max): ...

    @property
    def display_mount(self) -> np.ndarray:
        """
        (3, 3) rotation applied ONLY when rendering this robot in the 3D
        viewer (skeleton, coordinate frames, screw axes, Jacobian vectors,
        workspace/reachability/singularity clouds). It has no effect on
        Slist, home_T, dh_table/mdh_table, or any FK/IK/Jacobian
        computation -- purely how the robot looks on screen.

        Defaults to identity (no change). Override in a subclass whose
        native kinematic plane doesn't match the "Z is up" convention of
        the viewer -- e.g. a robot defined to move in the XY plane, which
        would otherwise render flat on the ground.
        """
        return np.eye(3)

    def random_config(self) -> np.ndarray:
        """Sample a uniformly random configuration within joint limits."""
        return np.random.uniform(self.q_min, self.q_max)

    def clamp(self, q: np.ndarray) -> np.ndarray:
        """Clamp a configuration to joint limits."""
        return np.clip(q, self.q_min, self.q_max)

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}', n_joints={self.n_joints})"
