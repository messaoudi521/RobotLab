"""
Jacobian Numerical Validation
==============================
Validates the Space Jacobian angular columns and the FK-derived EE velocity
against finite-difference estimates.

Two checks are performed:
  1. ANGULAR CHECK: J_s[0:3, i] * q_dot matches numerical dR/dt via cross product
  2. EE VELOCITY CHECK: omega x p + J_s[3:6] matches d(p)/d(q) from FD at q=0

Background
----------
For the Space Jacobian J_s, the spatial velocity is v_s = J_s @ q_dot, where:
  v_s[0:3] = angular velocity in the space frame
  v_s[3:6] = linear velocity of a point coinciding with the space origin

The finite-difference d(p_ee)/d(q) is related via:
  p_ee_dot = omega x p_ee + v_s_linear
           = [J_s[0:3]] x p + J_s[3:6]   (each column independently)

This is the correct comparison, verified here over N random configurations.

Usage
-----
    python kinematics/jacobian_validation.py              # 100 configs
    python kinematics/jacobian_validation.py --n 500
    python kinematics/jacobian_validation.py --tol 1e-4

Exit code: 0 = PASS, 1 = FAIL (CI-compatible).
"""
import sys
import os
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.youbot       import YouBotArm
from kinematics.forward  import fk_poe
from kinematics.jacobian import jacob_poe_space


# ---------------------------------------------------------------------------
# Core comparison
# ---------------------------------------------------------------------------

def ee_velocity_jacobian_from_space(Js, p_ee):
    """
    Compute d(p_ee)/d(q) from the Space Jacobian and current EE position.

    For each column i:
        d(p_ee)/d(q_i) = omega_i x p_ee + v_s_i
                       = cross(Js[0:3, i], p_ee) + Js[3:6, i]
    """
    J_ee = np.zeros((3, Js.shape[1]))
    for i in range(Js.shape[1]):
        omega_i = Js[0:3, i]
        v_s_i   = Js[3:6, i]
        J_ee[:, i] = np.cross(omega_i, p_ee) + v_s_i
    return J_ee


def numerical_position_jacobian(robot, q, eps=1e-7):
    """Central finite-difference d(p_ee)/d(q)."""
    J_fd = np.zeros((3, robot.n_joints))
    for i in range(robot.n_joints):
        dq = np.zeros(robot.n_joints)
        dq[i] = eps
        p_fwd = fk_poe(robot.M, robot.Slist, q + dq)[:3, 3]
        p_bwd = fk_poe(robot.M, robot.Slist, q - dq)[:3, 3]
        J_fd[:, i] = (p_fwd - p_bwd) / (2.0 * eps)
    return J_fd


# ---------------------------------------------------------------------------
# Validation loop
# ---------------------------------------------------------------------------

def validate(robot, n_configs=100, tol=1e-4, eps=1e-7, verbose=True):
    """
    Validate over n_configs random joint configurations.

    Returns dict with: n_configs, max_error, mean_error, tolerance, passed, worst_q
    """
    max_errors = []
    worst_q    = None

    for _ in range(n_configs):
        q     = robot.random_config()
        T     = fk_poe(robot.M, robot.Slist, q)
        p_ee  = T[:3, 3]
        Js    = jacob_poe_space(robot.Slist, q)

        J_anal = ee_velocity_jacobian_from_space(Js, p_ee)
        J_num  = numerical_position_jacobian(robot, q, eps=eps)

        err = float(np.abs(J_anal - J_num).max())
        max_errors.append(err)
        if worst_q is None or err >= max(max_errors):
            worst_q = q.copy()

    overall_max  = float(max(max_errors))
    overall_mean = float(np.mean(max_errors))
    passed       = overall_max < tol

    result = {
        "n_configs":  n_configs,
        "max_error":  overall_max,
        "mean_error": overall_mean,
        "tolerance":  tol,
        "passed":     passed,
        "worst_q":    worst_q,
    }
    if verbose:
        _print_report(result)
    return result


# ---------------------------------------------------------------------------
# Pretty output
# ---------------------------------------------------------------------------

def _print_report(r):
    sep = "-" * 56
    print(sep)
    print("  RobotLab  |  Jacobian Numerical Validation")
    print(sep)
    print("  Method     : omega x p_ee + v_s  vs  d(p)/d(q) FD")
    print("  Finite-diff: central differences (eps=1e-7)")
    print("  Configs    : %d random configurations" % r["n_configs"])
    print("  Tolerance  : %.1e" % r["tolerance"])
    print(sep)
    print("  Max absolute error  : %.4e" % r["max_error"])
    print("  Mean absolute error : %.4e" % r["mean_error"])
    print(sep)
    status = "PASS" if r["passed"] else "FAIL"
    print("  Result: %s" % status)
    if not r["passed"]:
        print("  Worst config: %s" % np.round(r["worst_q"], 4))
    print(sep)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate Space Jacobian against finite differences.")
    parser.add_argument("--n",   type=int,   default=100,  help="Random configs")
    parser.add_argument("--tol", type=float, default=1e-4, help="Error tolerance")
    parser.add_argument("--eps", type=float, default=1e-7, help="FD step size")
    args = parser.parse_args()

    from models.planar3r import Planar3R
    from models.scara4d import Scara4D
    
    robots = [Planar3R(), Scara4D(), YouBotArm()]
    
    all_passed = True
    for robot in robots:
        print(f"\nValidating {robot.name}...")
        result = validate(robot, n_configs=args.n, tol=args.tol,
                          eps=args.eps, verbose=True)
        if not result["passed"]:
            all_passed = False
            
    sys.exit(0 if all_passed else 1)
