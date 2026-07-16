import numpy as np
from .forward import fk_poe
from .jacobian import jacob_poe_space
from .screw_theory import MatrixExp6, VecTose3, so3ToVec

def num_ik_poe(Slist, M, T_sd, thetalist0, eomg, ev, max_iter=100, damping=0.1):
    """
    Numerical Inverse Kinematics using Damped Least Squares (DLS).
    Works well near singularities for 5-DOF arms.
    T_sd: Desired end-effector pose
    thetalist0: Initial guess
    eomg: Angular error tolerance
    ev: Linear error tolerance
    """
    thetalist = np.array(thetalist0).copy()
    i = 0
    maxiterations = max_iter
    
    T_sb = fk_poe(M, Slist, thetalist)
    Vb = MatrixLog6(np.dot(np.linalg.inv(T_sb), T_sd))
    Vs = np.dot(Adjoint(T_sb), se3ToVec(Vb))
    
    err = np.linalg.norm([Vs[0], Vs[1], Vs[2]]) > eomg or np.linalg.norm([Vs[3], Vs[4], Vs[5]]) > ev
    
    while err and i < maxiterations:
        J = jacob_poe_space(Slist, thetalist)
        # Damped least squares: \Delta q = J^T (J J^T + \lambda^2 I)^{-1} e
        # Since it's a 5DOF arm, J is 6x5, J J^T is 6x6.
        # Normal-equation form: J^T \Delta x = (J^T J + \lambda^2 I) \Delta q
        Jt = J.T
        JtJ = np.dot(Jt, J)
        delta_theta = np.dot(np.linalg.inv(JtJ + damping**2 * np.eye(JtJ.shape[0])), np.dot(Jt, Vs))
        
        thetalist = thetalist + delta_theta
        i = i + 1
        T_sb = fk_poe(M, Slist, thetalist)
        Vb = MatrixLog6(np.dot(np.linalg.inv(T_sb), T_sd))
        Vs = np.dot(Adjoint(T_sb), se3ToVec(Vb))
        err = np.linalg.norm([Vs[0], Vs[1], Vs[2]]) > eomg or np.linalg.norm([Vs[3], Vs[4], Vs[5]]) > ev
        
    return thetalist, not err


def _pose_twist_error(Slist, M, T_sd, q):
    T_sb = fk_poe(M, Slist, q)
    Vb = MatrixLog6(np.dot(np.linalg.inv(T_sb), T_sd))
    Vs = np.dot(Adjoint(T_sb), se3ToVec(Vb))
    return Vs, T_sb


def _pose_error_metrics(M, Slist, T_sd, q):
    T = fk_poe(M, Slist, q)
    pos_err = float(np.linalg.norm(T[:3, 3] - T_sd[:3, 3]))
    rot_err = MatrixLog3(T[:3, :3].T @ T_sd[:3, :3])
    orient_err = float(np.linalg.norm(so3ToVec(rot_err)))
    return pos_err, orient_err


def _default_rest_posture(robot, target_pos=None):
    q_min = robot.q_min
    q_max = robot.q_max
    q_rest = np.zeros(robot.n_joints, dtype=float)

    if robot.n_joints == 5 and all(t == "R" for t in robot.joint_types):
        q_rest[:] = [0.0, 0.65, -1.05, 0.55, 0.0]
    elif robot.n_joints == 4 and robot.joint_types == ["R", "R", "P", "R"]:
        q_rest[:] = [0.0, 0.0, 0.05, 0.0]
    else:
        q_rest = 0.5 * (q_min + q_max)

    if target_pos is not None and robot.n_joints > 0 and robot.joint_types[0] == "R":
        xy_norm = float(np.linalg.norm(target_pos[:2]))
        if xy_norm > 1e-6:
            q_rest[0] = np.arctan2(target_pos[1], target_pos[0])

    return robot.clamp(q_rest)


def num_ik_poe_weighted(
    Slist,
    M,
    T_sd,
    thetalist0,
    eomg,
    ev,
    max_iter=160,
    damping=0.08,
    orientation_weight=0.18,
    position_weight=1.0,
    q_min=None,
    q_max=None,
    rest_posture=None,
    posture_gain=0.015,
    max_step=0.18,
    collision_fn=None,
):
    """
    Damped least-squares IK with soft posture preference and optional collision
    rejection. This is better for interactive demos than a pure 6D solve,
    especially on 5-DOF arms where full pose targets may be over-constrained.
    """
    q = np.asarray(thetalist0, dtype=float).copy()
    n = len(q)
    q_min = np.asarray(q_min, dtype=float) if q_min is not None else None
    q_max = np.asarray(q_max, dtype=float) if q_max is not None else None
    if q_min is not None and q_max is not None:
        q = np.clip(q, q_min, q_max)
        span = np.maximum(q_max - q_min, 1e-6)
    else:
        span = np.ones(n)

    if rest_posture is not None:
        rest_posture = np.asarray(rest_posture, dtype=float)

    weights = np.array(
        [orientation_weight] * 3 + [position_weight] * 3,
        dtype=float,
    )

    ok = False
    for _ in range(max_iter):
        Vs, _ = _pose_twist_error(Slist, M, T_sd, q)
        angular_err = float(np.linalg.norm(Vs[:3]))
        linear_err = float(np.linalg.norm(Vs[3:]))
        if linear_err <= ev and angular_err <= eomg:
            ok = True
            break

        J = jacob_poe_space(Slist, q)
        Jw = J * weights[:, None]
        ew = Vs * weights
        A = Jw.T @ Jw + damping**2 * np.eye(n)
        b = Jw.T @ ew

        if rest_posture is not None and posture_gain > 0.0:
            posture_w = posture_gain / (span * span)
            A = A + np.diag(posture_w)
            b = b + posture_w * (rest_posture - q)

        try:
            delta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            delta = np.linalg.pinv(A) @ b

        step_norm = float(np.linalg.norm(delta))
        if step_norm > max_step:
            delta = delta * (max_step / step_norm)

        candidates = [q + delta, q + 0.5 * delta, q + 0.25 * delta]
        accepted = None
        for candidate in candidates:
            if q_min is not None and q_max is not None:
                candidate = np.clip(candidate, q_min, q_max)
            if collision_fn is None or collision_fn(candidate):
                accepted = candidate
                break
        if accepted is None:
            break
        q = accepted

    pos_err, orient_err = _pose_error_metrics(M, Slist, T_sd, q)
    ok = ok or (pos_err <= ev and orient_err <= eomg)
    return q, bool(ok)


def solve_natural_ik(
    robot,
    T_sd,
    q_current=None,
    ev=0.006,
    eomg=0.45,
    max_iter=180,
    collision_check=True,
):
    """
    Solve Cartesian IK for a demo-friendly arm posture.

    The solver tries several deterministic seeds, prefers position accuracy
    over exact orientation for under-actuated arms, and scores candidates by
    collision status, target error, distance from a ready posture, and motion
    from the current pose.
    """
    from analysis.collision import check_basic_collisions

    if q_current is None:
        q_current = np.zeros(robot.n_joints)
    q_current = robot.clamp(np.asarray(q_current, dtype=float))
    target_pos = np.asarray(T_sd[:3, 3], dtype=float)
    q_rest = _default_rest_posture(robot, target_pos)
    q_mid = robot.clamp(0.5 * (robot.q_min + robot.q_max))
    q_zero = robot.clamp(np.zeros(robot.n_joints))

    seeds = [q_current, q_rest, q_zero, q_mid, 0.5 * (q_current + q_rest)]
    if robot.n_joints == 5:
        base = q_rest[0]
        for shoulder, elbow, wrist in [
            (0.45, -0.10, 1.60),
            (0.65, -0.45, 1.20),
            (0.45, -0.75, 0.45),
            (0.85, -1.25, 0.55),
            (1.05, -1.55, 0.75),
        ]:
            seeds.append(robot.clamp(np.array([base, shoulder, elbow, wrist, 0.0])))
    elif robot.n_joints == 4 and robot.joint_types == ["R", "R", "P", "R"]:
        home_z = float(robot.home_T[2, 3])
        q3 = np.clip(home_z - target_pos[2], robot.q_min[2], robot.q_max[2])
        seeds.append(robot.clamp(np.array([q_rest[0], 0.0, q3, 0.0])))

    def safe(q):
        return (not collision_check) or (not check_basic_collisions(robot, q).collides)

    span = np.maximum(robot.q_max - robot.q_min, 1e-6)
    candidates = []

    def add_candidate(q_sol, raw_ok):
        q_sol = robot.clamp(np.asarray(q_sol, dtype=float))
        pos_err, orient_err = _pose_error_metrics(robot.M, robot.Slist, T_sd, q_sol)
        collision = check_basic_collisions(robot, q_sol)
        comfort = float(np.linalg.norm((q_sol - q_rest) / span))
        motion = float(np.linalg.norm((q_sol - q_current) / span))
        limit_margin = np.minimum(q_sol - robot.q_min, robot.q_max - q_sol) / span
        limit_penalty = float(np.mean(np.clip(0.08 - limit_margin, 0.0, None)))
        radial_norm = float(np.linalg.norm(target_pos[:2]))
        backward_penalty = 0.0
        if radial_norm > 1e-6:
            radial = target_pos[:2] / radial_norm
            projections = collision.points[2:, :2] @ radial
            backward_penalty = float(np.sum(np.clip(-projections, 0.0, None)))
        score = (
            1000.0 * pos_err
            + 0.2 * orient_err
            + 0.35 * comfort
            + 0.08 * motion
            + 10.0 * limit_penalty
            + 20.0 * backward_penalty
            + (1000.0 if collision.collides else 0.0)
        )
        ok = bool(raw_ok and pos_err <= max(ev * 2.0, 0.012) and not collision.collides)
        candidates.append((score, q_sol, ok, pos_err, orient_err, collision))

    try:
        from scipy.optimize import least_squares

        def residual(q):
            T = fk_poe(robot.M, robot.Slist, q)
            pos = (T[:3, 3] - target_pos) / max(ev, 1e-4)
            rot_vec = so3ToVec(MatrixLog3(T[:3, :3].T @ T_sd[:3, :3]))
            orient = 0.01 * rot_vec / max(eomg, 1e-3)
            comfort = 0.08 * (q - q_rest) / span
            motion = 0.03 * (q - q_current) / span
            return np.r_[pos, orient, comfort, motion]

        finish_seeds = [q_current, q_rest, 0.5 * (q_current + q_rest)]
        if robot.n_joints == 5:
            base = q_rest[0]
            finish_seeds.extend([
                robot.clamp(np.array([base, 0.45, -0.10, 1.60, 0.0])),
                robot.clamp(np.array([base, 0.65, -0.45, 1.20, 0.0])),
            ])
        elif robot.n_joints == 4 and robot.joint_types == ["R", "R", "P", "R"]:
            finish_seeds.append(seeds[-1])

        for seed in finish_seeds:
            result = least_squares(
                residual,
                robot.clamp(np.asarray(seed, dtype=float)),
                bounds=(robot.q_min, robot.q_max),
                max_nfev=90,
                ftol=1e-5,
                xtol=1e-5,
                gtol=1e-5,
                x_scale=span,
            )
            pos_err, _ = _pose_error_metrics(robot.M, robot.Slist, T_sd, result.x)
            add_candidate(result.x, result.success and pos_err <= max(ev * 2.0, 0.012))
    except Exception:
        pass

    if not candidates:
        seen = set()
        for seed in seeds:
            seed = robot.clamp(np.asarray(seed, dtype=float))
            key = tuple(np.round(seed, 4))
            if key in seen:
                continue
            seen.add(key)

            q_sol, raw_ok = num_ik_poe_weighted(
                robot.Slist,
                robot.M,
                T_sd,
                seed,
                eomg=eomg,
                ev=ev,
                max_iter=min(max_iter, 80),
                q_min=robot.q_min,
                q_max=robot.q_max,
                rest_posture=q_rest,
                collision_fn=safe,
            )
            add_candidate(q_sol, raw_ok)

    candidates.sort(key=lambda item: item[0])
    _, q_best, ok, pos_err, orient_err, collision = candidates[0]
    info = {
        "ok": ok,
        "position_error": pos_err,
        "orientation_error": orient_err,
        "collision": collision,
        "rest_posture": q_rest,
    }
    return q_best, ok, info

def MatrixLog3(R):
    acosinput = (np.trace(R) - 1) / 2.0
    if acosinput >= 1:
        return np.zeros((3, 3))
    elif acosinput <= -1:
        if not NearZero(1 + R[2][2]):
            omg = (1.0 / np.sqrt(2 * (1 + R[2][2]))) * np.array([R[0][2], R[1][2], 1 + R[2][2]])
        elif not NearZero(1 + R[1][1]):
            omg = (1.0 / np.sqrt(2 * (1 + R[1][1]))) * np.array([R[0][1], 1 + R[1][1], R[2][1]])
        else:
            omg = (1.0 / np.sqrt(2 * (1 + R[0][0]))) * np.array([1 + R[0][0], R[1][0], R[2][0]])
        return VecToso3(np.pi * omg)
    else:
        theta = np.arccos(acosinput)
        return theta / 2.0 / np.sin(theta) * (R - R.T)

def MatrixLog6(T):
    R = T[0:3, 0:3]
    p = T[0:3, 3]
    omgmat = MatrixLog3(R)
    if np.array_equal(omgmat, np.zeros((3, 3))):
        return np.r_[np.c_[np.zeros((3, 3)), [T[0][3], T[1][3], T[2][3]]],
                     [[0, 0, 0, 0]]]
    else:
        theta = np.arccos((np.trace(R) - 1) / 2.0)
        I = np.eye(3)
        Ginv = I - 0.5 * omgmat + (1.0 / theta - 0.5 / np.tan(theta / 2.0)) * np.dot(omgmat, omgmat) / theta
        v = np.dot(Ginv, p)
        return np.r_[np.c_[omgmat, v], [[0, 0, 0, 0]]]

def NearZero(z):
    return abs(z) < 1e-6

def se3ToVec(se3mat):
    return np.r_[so3ToVec(se3mat[0:3, 0:3]), se3mat[0:3, 3]]
    
def Adjoint(T):
    R = T[0:3, 0:3]
    p = T[0:3, 3]
    from .screw_theory import VecToso3
    return np.r_[np.c_[R, np.zeros((3, 3))],
                 np.c_[np.dot(VecToso3(p), R), R]]
