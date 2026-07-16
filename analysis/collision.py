from dataclasses import dataclass

import numpy as np

from kinematics.screw_theory import MatrixExp6, VecTose3


@dataclass
class CollisionResult:
    collides: bool
    messages: list[str]
    min_clearance: float
    points: np.ndarray


def link_points(robot, q: np.ndarray) -> np.ndarray:
    """
    Return base, joint, and tool-tip points in the robot's kinematic frame.
    Display-only mount rotations are intentionally not applied here.
    """
    n = robot.n_joints
    q = np.asarray(q, dtype=float)
    joint_home = np.asarray(robot.joint_positions_home, dtype=float)
    tip_home = np.asarray(robot.home_T, dtype=float)[:3, 3]
    home_pts = np.vstack([[0.0, 0.0, 0.0], joint_home, tip_home])

    transforms = [np.eye(4)]
    T = np.eye(4)
    Slist = robot.Slist
    for i in range(n):
        T = T @ MatrixExp6(VecTose3(Slist[:, i] * q[i]))
        transforms.append(T.copy())

    frame_transforms = (
        [transforms[0]]
        + [transforms[k - 1] for k in range(1, n + 1)]
        + [transforms[n]]
    )

    pts = []
    for Tk, p_home in zip(frame_transforms, home_pts):
        pts.append((Tk @ np.append(p_home, 1.0))[:3])
    return np.asarray(pts, dtype=float)


def _point_segment_distance(p, a, b) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    closest = a + t * ab
    return float(np.linalg.norm(p - closest))


def _segment_distance(a, b, c, d) -> float:
    """
    Minimum distance between two 3D line segments.
    Based on the closest-points formulation from Real-Time Collision Detection.
    """
    u = b - a
    v = d - c
    w = a - c
    aa = float(np.dot(u, u))
    bb = float(np.dot(u, v))
    cc = float(np.dot(v, v))
    dd = float(np.dot(u, w))
    ee = float(np.dot(v, w))
    denom = aa * cc - bb * bb

    if aa <= 1e-12:
        return _point_segment_distance(a, c, d)
    if cc <= 1e-12:
        return _point_segment_distance(c, a, b)

    if denom <= 1e-12:
        s = 0.0
    else:
        s = np.clip((bb * ee - cc * dd) / denom, 0.0, 1.0)

    t = (bb * s + ee) / cc
    if t < 0.0:
        t = 0.0
        s = np.clip(-dd / aa, 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = np.clip((bb - dd) / aa, 0.0, 1.0)

    p1 = a + s * u
    p2 = c + t * v
    return float(np.linalg.norm(p1 - p2))


def check_basic_collisions(
    robot,
    q: np.ndarray,
    floor_z: float = 0.0,
    link_radius: float = 0.025,
    base_radius: float = 0.055,
    base_height: float | None = None,
) -> CollisionResult:
    """
    Conservative link-segment collision check for demos.

    It checks floor clearance, a simple cylindrical base keep-out area, and
    non-adjacent link self-intersections. It is not a replacement for mesh
    collision, but it catches the obvious unsafe postures that make an IK demo
    look wrong.
    """
    pts = link_points(robot, q)
    messages: list[str] = []
    min_clearance = float("inf")

    moving_pts = pts[2:] if len(pts) > 2 else pts
    floor_clearance = float(np.min(moving_pts[:, 2]) - floor_z)
    min_clearance = min(min_clearance, floor_clearance)
    if floor_clearance < 0.0:
        messages.append("link below floor clearance")

    lengths = getattr(robot, "link_lengths", [])
    if base_height is None:
        base_height = float(lengths[0]) if lengths else 0.12

    segments = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]

    # Ignore the base column itself and check later links against a base cylinder.
    for i, (a, b) in enumerate(segments[2:], start=2):
        samples = np.linspace(0.0, 1.0, 9)[:, None]
        seg_pts = a + samples * (b - a)
        in_height = (seg_pts[:, 2] >= floor_z) & (seg_pts[:, 2] < base_height - link_radius)
        radial = np.linalg.norm(seg_pts[:, :2], axis=1)
        clearances = radial - (base_radius + link_radius)
        if np.any(in_height):
            local_clearance = float(np.min(clearances[in_height]))
            min_clearance = min(min_clearance, local_clearance)
            if local_clearance < 0.0:
                messages.append(f"link {i + 1} intersects base keep-out")

    for i, (a, b) in enumerate(segments):
        for j in range(i + 2, len(segments)):
            c, d = segments[j]
            dist = _segment_distance(a, b, c, d)
            clearance = dist - 2.0 * link_radius
            min_clearance = min(min_clearance, clearance)
            if clearance < 0.0:
                messages.append(f"links {i + 1} and {j + 1} overlap")

    if min_clearance == float("inf"):
        min_clearance = 0.0

    return CollisionResult(
        collides=bool(messages),
        messages=messages,
        min_clearance=float(min_clearance),
        points=pts,
    )


def is_collision_free(robot, q: np.ndarray) -> bool:
    return not check_basic_collisions(robot, q).collides
