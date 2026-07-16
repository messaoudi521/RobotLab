"""
Performance benchmark suite.
Measures FK, IK, Jacobian, and workspace generation throughput.
"""
import time
import numpy as np
from kinematics.forward  import fk_poe
from kinematics.jacobian import jacob_poe_space
from kinematics.numerical_ik import num_ik_poe


class BenchmarkSuite:

    def __init__(self, robot):
        self.robot   = robot
        self.results = {}

    # ── individual benchmarks ─────────────────────────────────────────────────

    def bench_fk(self, n: int = 1000) -> dict:
        qs = [self.robot.random_config() for _ in range(n)]
        t0 = time.perf_counter()
        for q in qs:
            fk_poe(self.robot.M, self.robot.Slist, q)
        elapsed = time.perf_counter() - t0
        result = {"n": n, "total_s": elapsed, "per_eval_ms": elapsed / n * 1000}
        self.results["FK"] = result
        return result

    def bench_jacobian(self, n: int = 1000) -> dict:
        qs = [self.robot.random_config() for _ in range(n)]
        t0 = time.perf_counter()
        for q in qs:
            jacob_poe_space(self.robot.Slist, q)
        elapsed = time.perf_counter() - t0
        result = {"n": n, "total_s": elapsed, "per_eval_ms": elapsed / n * 1000}
        self.results["Jacobian"] = result
        return result

    def bench_ik(self, n: int = 100) -> dict:
        """IK from random starts toward random reachable targets."""
        iters_list = []
        success    = 0
        t0         = time.perf_counter()
        for _ in range(n):
            q_target = self.robot.random_config()
            T_target = fk_poe(self.robot.M, self.robot.Slist, q_target)
            q_init   = self.robot.random_config()
            q_sol, ok = num_ik_poe(
                self.robot.Slist, self.robot.M, T_target,
                q_init, eomg=0.01, ev=0.001, max_iter=50)
            if ok:
                success += 1
        elapsed = time.perf_counter() - t0
        result = {
            "n": n, "success_rate": success / n,
            "total_s": elapsed, "per_solve_ms": elapsed / n * 1000,
        }
        self.results["IK"] = result
        return result

    def bench_workspace(self, n: int = 5000) -> dict:
        from analysis.workspace import generate_workspace_data
        t0 = time.perf_counter()
        pts, manip, sv = generate_workspace_data(self.robot, n)
        elapsed = time.perf_counter() - t0
        result = {
            "n": n, "total_s": elapsed,
            "per_sample_ms": elapsed / n * 1000,
            "workspace_volume_approx": float(
                np.prod(pts.max(axis=0) - pts.min(axis=0))),
        }
        self.results["Workspace"] = result
        return result

    # ── run all ───────────────────────────────────────────────────────────────

    def run_all(self, fk_n=1000, jac_n=1000, ik_n=100, ws_n=3000) -> dict:
        self.bench_fk(fk_n)
        self.bench_jacobian(jac_n)
        self.bench_ik(ik_n)
        self.bench_workspace(ws_n)
        return self.results

    # ── pretty print ─────────────────────────────────────────────────────────

    def summary(self) -> str:
        lines = ["=" * 52, "  BENCHMARK RESULTS", "=" * 52]
        for name, r in self.results.items():
            lines.append(f"\n  [{name}]")
            for k, v in r.items():
                if isinstance(v, float):
                    lines.append(f"    {k:<24s}: {v:.4f}")
                else:
                    lines.append(f"    {k:<24s}: {v}")
        lines.append("=" * 52)
        return "\n".join(lines)
