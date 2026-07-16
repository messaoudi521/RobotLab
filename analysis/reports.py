"""
Comprehensive Analysis Report generator.
Covers: trajectory, Jacobian statistics, singularities,
manipulability, workspace statistics, and timing.
"""
import time
import datetime
import numpy as np
from kinematics.forward    import fk_poe
from kinematics.jacobian   import jacob_poe_space
from analysis.singularity  import check_singularity, singularity_measure
from analysis.dexterity    import manipulability_index, condition_number


class AnalysisReport:

    def __init__(self, robot):
        self.robot   = robot
        self.sections = []

    def _header(self, title: str) -> str:
        bar = "-" * 54
        return f"\n{bar}\n  {title}\n{bar}"

    # ── robot summary ─────────────────────────────────────────────────────────

    def add_robot_summary(self, convention: str = "PoE"):
        lines = [self._header("Robot Configuration")]
        lines.append(f"  Name       : {self.robot.name}")
        lines.append(f"  DOF        : {self.robot.n_joints}")
        lines.append(f"  Convention : {convention}")
        L = self.robot.link_lengths
        for i, l in enumerate(L):
            lines.append(f"  L{i+1}         : {l:.4f} m")
        lines.append("")
        lines.append("  Joint Limits (rad):")
        for i in range(self.robot.n_joints):
            lines.append(f"    q{i+1} : [{self.robot.q_min[i]:+.3f}, {self.robot.q_max[i]:+.3f}]")
        self.sections.append("\n".join(lines))

    # ── current pose ──────────────────────────────────────────────────────────

    def add_pose_analysis(self, q: np.ndarray):
        T = fk_poe(self.robot.M, self.robot.Slist, q)
        J = jacob_poe_space(self.robot.Slist, q)
        is_sing, sv_min = check_singularity(J)
        manip  = manipulability_index(J)
        cond   = condition_number(J)
        _, S, _ = np.linalg.svd(J)

        lines = [self._header("Current Pose Analysis")]
        lines.append(f"  Joint config (rad) : {np.round(q, 4).tolist()}")
        lines.append(f"  EE Position        : X={T[0,3]:+.4f}  Y={T[1,3]:+.4f}  Z={T[2,3]:+.4f}")
        lines.append(f"  Manipulability (w) : {manip:.6f}")
        lines.append(f"  Condition number   : {cond:.4f}")
        lines.append(f"  Min singular value : {sv_min:.6f}")
        lines.append(f"  Near singularity?  : {'YES' if is_sing else 'No'}")
        lines.append(f"  Singular values    : {np.round(S, 5).tolist()}")
        self.sections.append("\n".join(lines))

    # ── trajectory ────────────────────────────────────────────────────────────

    def add_trajectory_analysis(self, trajectory: list):
        if not trajectory:
            return
        t0 = time.perf_counter()
        singular_steps = []
        collision_steps = []
        manip_vals = []
        cond_vals  = []

        for i, q in enumerate(trajectory):
            J = jacob_poe_space(self.robot.Slist, q)
            is_sing, sv_min = check_singularity(J, tol=0.01)
            manip_vals.append(manipulability_index(J))
            cond_vals.append(condition_number(J))
            if is_sing:
                singular_steps.append((i, sv_min))
            T_ee = fk_poe(self.robot.M, self.robot.Slist, q)
            if T_ee[2, 3] < 0.0:
                collision_steps.append((i, T_ee[2, 3]))

        elapsed = time.perf_counter() - t0
        lines = [self._header("Trajectory Analysis")]
        lines.append(f"  Steps evaluated    : {len(trajectory)}")
        lines.append(f"  Analysis time      : {elapsed*1000:.2f} ms")
        lines.append(f"  Mean manipulability: {np.mean(manip_vals):.6f}")
        lines.append(f"  Min manipulability : {np.min(manip_vals):.6f}  (step {int(np.argmin(manip_vals))})")
        lines.append(f"  Max condition num  : {np.nanmax([c for c in cond_vals if np.isfinite(c)]):.4f}")
        lines.append(f"\n  Singularity Detections: {len(singular_steps)}")
        for step, sv in singular_steps[:10]:
            lines.append(f"    step {step:4d}  sigma_min={sv:.5f}")
        if len(singular_steps) > 10:
            lines.append(f"    ... and {len(singular_steps)-10} more")
        lines.append(f"\n  Floor Collisions (Z < 0): {len(collision_steps)}")
        for step, z in collision_steps[:5]:
            lines.append(f"    step {step:4d}  Z={z:.4f} m")
        self.sections.append("\n".join(lines))

    # ── workspace stats ───────────────────────────────────────────────────────

    def add_workspace_stats(self, points: np.ndarray,
                            manip_vals: np.ndarray, min_sv_vals: np.ndarray):
        volume = float(np.prod(points.max(axis=0) - points.min(axis=0)))
        lines = [self._header("Workspace Statistics")]
        lines.append(f"  Samples           : {len(points):,}")
        lines.append(f"  Bounding box vol  : {volume:.4f} m^3")
        lines.append(f"  X range           : [{points[:,0].min():+.3f}, {points[:,0].max():+.3f}]")
        lines.append(f"  Y range           : [{points[:,1].min():+.3f}, {points[:,1].max():+.3f}]")
        lines.append(f"  Z range           : [{points[:,2].min():+.3f}, {points[:,2].max():+.3f}]")
        lines.append(f"  Mean manipulab.   : {manip_vals.mean():.6f}")
        lines.append(f"  Near-singular frac: {(min_sv_vals < 0.01).mean()*100:.1f} %")
        self.sections.append("\n".join(lines))

    # ── write to file ─────────────────────────────────────────────────────────

    def save(self, filepath: str):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        header = (
            f"{'=' * 58}\n"
            "  RobotLab Analysis Report\n"
            f"  Generated: {now}\n"
            f"{'=' * 58}\n"
        )
        body = "\n".join(self.sections)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(header + body + "\n")
        return filepath
