"""
RobotLab PySide6 GUI.
"""
import sys
import threading
import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QComboBox, QPushButton, QFileDialog, QGroupBox,
    QTabWidget, QFormLayout, QMessageBox, QCheckBox,
    QProgressBar, QScrollArea, QSpinBox, QDoubleSpinBox, QLineEdit
)
from PySide6.QtCore import Qt, QTimer, Signal, QObject
from PySide6.QtGui import QFont

from models.youbot       import YouBotArm
from models.planar3r     import Planar3R
from models.scara4d      import Scara4D
from models.dh_model     import DHModel
from models.mdh_model    import MDHModel
from kinematics.forward      import fk_dh, fk_mdh, fk_poe
from kinematics.jacobian     import jacob_poe_space
from kinematics.numerical_ik import solve_natural_ik
from mathlib.so3                import rpy_to_rot, rot_to_rpy
from trajectory.cubic        import cubic_trajectory
from trajectory.quintic      import quintic_trajectory
from analysis.workspace      import generate_workspace_data
from analysis.collision      import check_basic_collisions
from analysis.reports        import AnalysisReport
from analysis.benchmark      import BenchmarkSuite
from visualization.robot3d   import Robot3DPlotter
from utils.logger            import log


# ---------------------------------------------------------------------------
# Background workspace worker
# ---------------------------------------------------------------------------

class _WsSignals(QObject):
    finished = Signal(object, object, object)


class _WsWorker(threading.Thread):
    def __init__(self, robot, n_samples, signals):
        super().__init__(daemon=True)
        self.robot = robot
        self.n_samples = n_samples
        self.signals = signals

    def run(self):
        pts, manip, min_sv = generate_workspace_data(self.robot, self.n_samples)
        self.signals.finished.emit(pts, manip, min_sv)


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    SCALE = 1000  # slider int / SCALE = radians

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RobotLab: Multi-DOF Robotic Manipulator Framework")
        self.resize(1400, 850)

        self.robots = {
            "KUKA youBot 5DOF": YouBotArm(),
            "SCARA 4DOF": Scara4D(),
            "Planar 3R": Planar3R()
        }
        self.robot = self.robots["KUKA youBot 5DOF"]
        self.dh    = DHModel()
        self.mdh   = MDHModel()
        self.poe   = self.robot   # alias for plotter compatibility
        log.info("Robot loaded: %s", self.robot)

        self.current_q       = np.zeros(5)
        self.current_model   = "PoE"
        self.anim_timer      = QTimer()
        self.anim_timer.timeout.connect(self._anim_step)
        self.anim_index      = 0
        self.anim_trajectory = []

        self._ws_points = None
        self._ws_manip  = None
        self._ws_min_sv = None

        self._dragging = False

        self._build_ui()
        self._update_robot()

    # =======================================================================
    # BUILD UI
    # =======================================================================

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QHBoxLayout(root)
        root_layout.setSpacing(6)

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(360)
        self.tabs.setMaximumWidth(430)
        root_layout.addWidget(self.tabs)

        self.tabs.addTab(self._build_kinematics_tab(),    "Kinematics")
        self.tabs.addTab(self._build_visualization_tab(), "Visualization")
        self.tabs.addTab(self._build_trajectory_tab(),    "Trajectory")
        self.tabs.addTab(self._build_robot_tab(),         "Robot")
        self.tabs.addTab(self._build_validation_tab(),    "Validation")

        # Matplotlib panel
        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.setSpacing(2)
        pl.setContentsMargins(0, 0, 0, 0)
        self.fig     = plt.figure(figsize=(8, 7), facecolor="#12121f")
        self.ax      = self.fig.add_subplot(111, projection="3d", facecolor="#1a1a2e")
        self.canvas  = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, pw)
        pl.addWidget(self.toolbar)
        pl.addWidget(self.canvas)
        self.plotter = Robot3DPlotter(self.ax, self.fig)
        self.canvas.mpl_connect("button_press_event",   self._canvas_click)
        self.canvas.mpl_connect("button_release_event", self._canvas_release)
        self.canvas.mpl_connect("motion_notify_event",  self._canvas_drag)
        self.canvas.mpl_connect("scroll_event",         self._canvas_scroll)
        root_layout.addWidget(pw, 1)

    # -----------------------------------------------------------------------
    # TAB 1 -- Kinematics
    # -----------------------------------------------------------------------

    def _build_kinematics_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner  = QWidget()
        layout = QVBoxLayout(inner)
        layout.setSpacing(8)

        # Robot selector
        g_rob = QGroupBox("Robot Selection")
        gl_rob = QVBoxLayout()
        self.robot_combo = QComboBox()
        self.robot_combo.addItems(list(self.robots.keys()))
        self.robot_combo.setCurrentText(self.robot.name)
        self.robot_combo.currentTextChanged.connect(self._on_robot_change)
        gl_rob.addWidget(self.robot_combo)
        g_rob.setLayout(gl_rob)
        layout.addWidget(g_rob)

        # Model selector
        g = QGroupBox("Kinematic Convention")
        gl = QVBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.addItems(["PoE", "DH", "MDH"])
        self.model_combo.currentTextChanged.connect(self._on_model_change)
        gl.addWidget(self.model_combo)
        g.setLayout(gl)
        layout.addWidget(g)

        # FK Inputs (dynamic)
        self.joint_inputs_group = QGroupBox("Forward Kinematics (Joint Angles/Positions)")
        self.joint_inputs_layout = QVBoxLayout()
        self.joint_inputs_group.setLayout(self.joint_inputs_layout)
        layout.addWidget(self.joint_inputs_group)
        self.joint_inputs = []
        self._build_joint_inputs()

        # FK readout
        g = QGroupBox("End-Effector Pose (FK Output)")
        gl = QVBoxLayout()
        self.fk_label = QLabel("--")
        self.fk_label.setWordWrap(True)
        self.fk_label.setFont(QFont("Courier", 9))
        gl.addWidget(self.fk_label)
        g.setLayout(gl)
        layout.addWidget(g)

        # IK input
        g = QGroupBox("Inverse Kinematics (Cartesian Target)")
        gl = QFormLayout()
        self.ik_inputs = {}
        for key, val in [("X","0.300"),("Y","0.000"),("Z","0.300"),
                          ("Roll","0.000"),("Pitch","1.570"),("Yaw","0.000")]:
            w = QLineEdit(val)
            self.ik_inputs[key] = w
            gl.addRow("%s:" % key, w)
        btn_ik = QPushButton("IK Solve")
        btn_ik.clicked.connect(self.solve_ik)
        gl.addRow(btn_ik)
        g.setLayout(gl)
        layout.addWidget(g)

        # Trajectory & Analysis
        g = QGroupBox("Trajectory and Analysis")
        gl = QFormLayout()
        self.traj_time_spin = QDoubleSpinBox()
        self.traj_time_spin.setRange(0.5, 20.0)
        self.traj_time_spin.setValue(2.0)
        self.traj_time_spin.setSuffix(" s")
        self.traj_steps_spin = QSpinBox()
        self.traj_steps_spin.setRange(10, 500)
        self.traj_steps_spin.setValue(60)
        gl.addRow("Duration:", self.traj_time_spin)
        gl.addRow("Steps:",    self.traj_steps_spin)
        for label, slot in [
            ("Animate to Target",        self.start_animation),
            ("Generate Analysis Report", self.generate_report),
            ("Clear Path Trace",         self._clear_path),
            ("Run Benchmark",            self.run_benchmark),
        ]:
            b = QPushButton(label)
            b.clicked.connect(slot)
            gl.addRow(b)
        g.setLayout(gl)
        layout.addWidget(g)

        # Export
        g = QGroupBox("Export")
        gl = QVBoxLayout()
        for label, slot in [
            ("Export Kinematic Matrix",   self.export_t),
            ("Export Jacobian Matrix",    self.export_j),
            ("Export Dynamic Matrix",     self.export_d),
            ("Export Workspace Points",   self.export_workspace),
            ("Export Manipulability Map", self.export_manip),
        ]:
            b = QPushButton(label)
            b.clicked.connect(slot)
            gl.addWidget(b)
        g.setLayout(gl)
        layout.addWidget(g)

        layout.addStretch()
        scroll.setWidget(inner)
        return scroll

    # -----------------------------------------------------------------------
    # TAB 2 -- Visualization
    # -----------------------------------------------------------------------

    def _build_visualization_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner  = QWidget()
        layout = QVBoxLayout(inner)
        layout.setSpacing(8)

        g = QGroupBox("Overlay Layers")
        gl = QVBoxLayout()
        self.cb_frames    = self._make_cb("Coordinate Frames (DH / PoE)", False, gl)
        self.cb_screws    = self._make_cb("PoE Screw Axes",               False, gl)
        self.cb_jac_vecs  = self._make_cb("Jacobian Velocity Vectors",    False, gl)
        self.cb_ellipsoid = self._make_cb("Manipulability Ellipsoid",     False, gl)
        self.cb_path      = self._make_cb("End-Effector Path Trace",      True,  gl)
        g.setLayout(gl)
        layout.addWidget(g)

        g = QGroupBox("Appearance")
        gl = QVBoxLayout()
        self.cb_theme = QComboBox()
        self.cb_theme.addItems(["Dark Mode", "Light Mode"])
        self.cb_theme.currentTextChanged.connect(self._on_theme_change)
        gl.addWidget(self.cb_theme)
        g.setLayout(gl)
        layout.addWidget(g)

        g = QGroupBox("Workspace Analysis")
        gl = QFormLayout()
        self.ws_samples_spin = QSpinBox()
        self.ws_samples_spin.setRange(500, 50000)
        self.ws_samples_spin.setValue(5000)
        self.ws_samples_spin.setSingleStep(500)
        gl.addRow("Samples:", self.ws_samples_spin)
        self.ws_progress = QProgressBar()
        self.ws_progress.setRange(0, 0)
        self.ws_progress.setVisible(False)
        gl.addRow(self.ws_progress)
        btn_gen = QPushButton("Generate Workspace")
        btn_gen.clicked.connect(self._generate_workspace)
        gl.addRow(btn_gen)
        self.cb_ws    = self._make_cb_form("Show Workspace Cloud",       False, gl)
        self.cb_reach = self._make_cb_form("Show Reachability Map",      False, gl)
        self.cb_sing  = self._make_cb_form("Show Singularity Heat Map",  False, gl)
        g.setLayout(gl)
        layout.addWidget(g)

        g = QGroupBox("Colour Map Key")
        gl = QVBoxLayout()
        gl.addWidget(QLabel("Workspace:     Plasma (blue=low manip, yellow=high)"))
        gl.addWidget(QLabel("Reachability:  Green=dexterous, Red=marginal"))
        gl.addWidget(QLabel("Singularity:   Red=near-singular, Green=dexterous"))
        g.setLayout(gl)
        layout.addWidget(g)

        layout.addStretch()
        scroll.setWidget(inner)
        return scroll


    # -----------------------------------------------------------------------
    # TAB 3 -- Trajectory Planning
    # -----------------------------------------------------------------------

    def _build_trajectory_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner  = QWidget()
        layout = QVBoxLayout(inner)
        layout.setSpacing(8)

        # ── Start Configuration ──────────────────────────────────────────
        g = QGroupBox("Start Configuration (Joint Angles)")
        gl = QFormLayout()
        self.traj_start_inputs = []
        for i in range(5):
            sb = QDoubleSpinBox()
            sb.setRange(-360, 360)
            sb.setDecimals(2)
            sb.setSingleStep(1.0)
            sb.setSuffix(" deg")
            sb.setValue(0.0)
            self.traj_start_inputs.append(sb)
            gl.addRow(f"q{i+1} start:", sb)
        btn_capture = QPushButton("\u2191  Capture Current Pose as Start")
        btn_capture.clicked.connect(self._traj_capture_start)
        btn_capture.setStyleSheet("background:#1B5E20;color:white;padding:5px;")
        gl.addRow(btn_capture)
        g.setLayout(gl)
        layout.addWidget(g)

        # ── Target Configuration ─────────────────────────────────────────
        g = QGroupBox("Target Configuration (Joint Angles)")
        gl = QFormLayout()
        self.traj_target_inputs = []
        for i in range(5):
            sb = QDoubleSpinBox()
            sb.setRange(-360, 360)
            sb.setDecimals(2)
            sb.setSingleStep(1.0)
            sb.setSuffix(" deg")
            sb.setValue(0.0)
            self.traj_target_inputs.append(sb)
            gl.addRow(f"q{i+1} target:", sb)
        btn_capture_t = QPushButton("\u2191  Capture Current Pose as Target")
        btn_capture_t.clicked.connect(self._traj_capture_target)
        btn_capture_t.setStyleSheet("background:#1A237E;color:white;padding:5px;")
        gl.addRow(btn_capture_t)
        g.setLayout(gl)
        layout.addWidget(g)

        # ── Trajectory Parameters ────────────────────────────────────────
        g = QGroupBox("Trajectory Parameters")
        gl = QFormLayout()
        self.traj_method_combo = QComboBox()
        self.traj_method_combo.addItems(["Cubic Polynomial", "Quintic Polynomial"])
        gl.addRow("Method:", self.traj_method_combo)
        self.traj_tab_time_spin = QDoubleSpinBox()
        self.traj_tab_time_spin.setRange(0.5, 30.0)
        self.traj_tab_time_spin.setValue(3.0)
        self.traj_tab_time_spin.setSuffix(" s")
        gl.addRow("Duration:", self.traj_tab_time_spin)
        self.traj_tab_steps_spin = QSpinBox()
        self.traj_tab_steps_spin.setRange(10, 500)
        self.traj_tab_steps_spin.setValue(80)
        gl.addRow("Steps:", self.traj_tab_steps_spin)
        g.setLayout(gl)
        layout.addWidget(g)

        # ── Controls ─────────────────────────────────────────────────────
        g = QGroupBox("Execution")
        gl = QVBoxLayout()
        btn_plan = QPushButton("\u25b6  Plan & Animate Trajectory")
        btn_plan.setStyleSheet(
            "background:#E65100;color:white;font-weight:bold;padding:8px;font-size:13px;")
        btn_plan.clicked.connect(self._traj_plan_and_animate)
        gl.addWidget(btn_plan)
        btn_stop = QPushButton("\u25a0  Stop")
        btn_stop.clicked.connect(self.anim_timer.stop)
        gl.addWidget(btn_stop)
        self.traj_status_label = QLabel("Ready.")
        self.traj_status_label.setWordWrap(True)
        self.traj_status_label.setFont(QFont("Courier", 9))
        gl.addWidget(self.traj_status_label)
        g.setLayout(gl)
        layout.addWidget(g)

        layout.addStretch()
        scroll.setWidget(inner)
        return scroll

    # -----------------------------------------------------------------------
    # TAB 4 -- Validation Dashboard
    # -----------------------------------------------------------------------

    def _build_validation_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner  = QWidget()
        layout = QVBoxLayout(inner)
        layout.setSpacing(8)

        hdr = QLabel("RobotLab  \u00b7  Validation Centre")
        hdr.setAlignment(Qt.AlignCenter)
        hdr.setFont(QFont("Arial", 13, QFont.Bold))
        hdr.setStyleSheet("color:#40C4FF;padding:8px;")
        layout.addWidget(hdr)

        btn_run = QPushButton("\u25b6  Run Full Validation Suite")
        btn_run.setStyleSheet(
            "background:#0D47A1;color:white;font-weight:bold;padding:8px;font-size:13px;")
        btn_run.clicked.connect(self._run_validation)
        layout.addWidget(btn_run)

        g = QGroupBox("Automated Tests")
        gl = QVBoxLayout()
        self.val_tests_label = QLabel(self._val_ph_tests())
        self.val_tests_label.setFont(QFont("Courier", 9))
        self.val_tests_label.setWordWrap(True)
        gl.addWidget(self.val_tests_label)
        g.setLayout(gl)
        layout.addWidget(g)

        g = QGroupBox("Mathematical Consistency")
        gl = QVBoxLayout()
        self.val_math_label = QLabel(self._val_ph_math())
        self.val_math_label.setFont(QFont("Courier", 9))
        self.val_math_label.setWordWrap(True)
        gl.addWidget(self.val_math_label)
        g.setLayout(gl)
        layout.addWidget(g)

        g = QGroupBox("Performance Benchmark")
        gl = QVBoxLayout()
        self.val_bench_label = QLabel(self._val_ph_bench())
        self.val_bench_label.setFont(QFont("Courier", 9))
        self.val_bench_label.setWordWrap(True)
        gl.addWidget(self.val_bench_label)
        g.setLayout(gl)
        layout.addWidget(g)

        layout.addStretch()
        scroll.setWidget(inner)
        return scroll

    def _val_ph_tests(self):
        return (
            "  Press 'Run Full Validation Suite' to begin.\n\n"
            "  Tests cover:\n"
            "  \u2022 Forward Kinematics\n"
            "  \u2022 Inverse Kinematics\n"
            "  \u2022 Jacobian Accuracy\n"
            "  \u2022 Workspace Sampling\n"
            "  \u2022 Trajectory Interpolation"
        )

    def _val_ph_math(self):
        return "  DH \u2194 PoE FK comparison and\n  Jacobian finite-difference check\n  will appear here."

    def _val_ph_bench(self):
        return "  FK / IK / Workspace timing will appear here."

    # -----------------------------------------------------------------------
    # TAB 5 -- Robot Configuration
    # -----------------------------------------------------------------------


    def _build_robot_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner  = QWidget()
        layout = QVBoxLayout(inner)
        layout.setSpacing(8)

        self.lengths_group = QGroupBox("Link Lengths (metres)")
        self.lengths_layout = QFormLayout()
        self.lengths_group.setLayout(self.lengths_layout)
        layout.addWidget(self.lengths_group)

        self.limits_group = QGroupBox("Joint Limits")
        self.limits_layout = QFormLayout()
        self.limits_group.setLayout(self.limits_layout)
        layout.addWidget(self.limits_group)

        self.len_inputs = []
        self.min_inputs = []
        self.max_inputs = []
        self._build_config_inputs()

        btn_apply = QPushButton("Apply Configuration")
        btn_apply.setStyleSheet(
            "background:#1565C0;color:white;font-weight:bold;padding:6px;")
        btn_apply.clicked.connect(self.apply_configuration)
        layout.addWidget(btn_apply)

        btn_reset = QPushButton("Reset to youBot Defaults")
        btn_reset.clicked.connect(self._reset_config)
        layout.addWidget(btn_reset)

        layout.addStretch()
        scroll.setWidget(inner)
        return scroll

    # -----------------------------------------------------------------------
    # Checkbox helpers
    # -----------------------------------------------------------------------

    def _make_cb(self, text, default, layout):
        cb = QCheckBox(text)
        cb.setChecked(default)
        cb.stateChanged.connect(self._on_vis_toggle)
        layout.addWidget(cb)
        return cb

    def _make_cb_form(self, text, default, layout):
        cb = QCheckBox()
        cb.setChecked(default)
        cb.stateChanged.connect(self._on_ws_vis_toggle)
        layout.addRow(text, cb)
        return cb

    # =======================================================================
    # SIGNAL HANDLERS
    # =======================================================================

    def _on_model_change(self, text):
        self.current_model = text
        self._update_robot()

    # ── Trajectory Tab handlers ──────────────────────────────────────────────

    def _traj_capture_start(self):
        """Copy current joint configuration into the Start inputs."""
        for i in range(self.robot.n_joints):
            is_R = self.robot.joint_types[i] == 'R'
            val_ui = float(np.rad2deg(self.current_q[i]) if is_R else self.current_q[i])
            self.traj_start_inputs[i].setValue(val_ui)
        self.traj_status_label.setText("Start pose captured.")

    def _traj_capture_target(self):
        """Copy current joint configuration into the Target inputs."""
        for i in range(self.robot.n_joints):
            is_R = self.robot.joint_types[i] == 'R'
            val_ui = float(np.rad2deg(self.current_q[i]) if is_R else self.current_q[i])
            self.traj_target_inputs[i].setValue(val_ui)
        self.traj_status_label.setText("Target pose captured.")

    def _traj_plan_and_animate(self):
        """Build a trajectory from start to target using the selected method."""
        n  = self.robot.n_joints
        q0 = np.zeros(n)
        qf = np.zeros(n)
        for i in range(n):
            is_R = self.robot.joint_types[i] == 'R'
            q0[i] = float(np.deg2rad(self.traj_start_inputs[i].value())  if is_R else self.traj_start_inputs[i].value())
            qf[i] = float(np.deg2rad(self.traj_target_inputs[i].value()) if is_R else self.traj_target_inputs[i].value())

        tf    = self.traj_tab_time_spin.value()
        steps = self.traj_tab_steps_spin.value()
        method = self.traj_method_combo.currentText()

        if method == "Cubic Polynomial":
            traj, _ = cubic_trajectory(q0, qf, tf=tf, num_points=steps)
        else:
            traj, _ = quintic_trajectory(q0, qf, tf=tf, num_points=steps)

        self.anim_trajectory = list(traj)
        self.anim_index      = 0
        interval_ms = max(20, int(tf / steps * 1000))
        self.traj_status_label.setText(
            f"Method: {method}\nSteps: {steps}  Duration: {tf:.1f} s\nAnimating...")
        log.info("Trajectory planned: %s, %d steps, %.1f s", method, steps, tf)
        self.anim_timer.start(interval_ms)

    # ── Validation Tab handlers ──────────────────────────────────────────────

    def _run_validation(self):
        """Run unit tests, mathematical checks and benchmarks; update labels."""
        import subprocess, time, sys, os

        # ── 1. Unit Tests ────────────────────────────────────────────────
        try:
            project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=no"],
                capture_output=True, text=True, cwd=project_dir
            )
            out = result.stdout + result.stderr
            # In -v mode each test line ends with PASSED or FAILED
            passed = out.count(" PASSED")
            failed = out.count(" FAILED")
            total  = passed + failed

            # Count PASSED lines that also contain the suite filename
            def count_passed(fname):
                return sum(1 for ln in out.splitlines()
                           if fname in ln and "PASSED" in ln)
            def count_any(fname):
                return sum(1 for ln in out.splitlines() if fname in ln
                           and ("PASSED" in ln or "FAILED" in ln))

            suites = {
                "FK":         count_any("test_fk"),
                "IK":         count_any("test_ik"),
                "Jacobian":   count_any("test_jacobian"),
                "Workspace":  count_any("test_workspace"),
                "Trajectory": count_any("test_trajectory"),
                "Planar 3R":  count_any("test_planar3r"),
                "SCARA 4D":   count_any("test_scara"),
                "YouBot":     count_any("test_youbot"),
            }
            lines = []
            for k, v in suites.items():
                mark = "✓" if v > 0 else "–"
                lines.append(f"  {mark}  {k:<14}  {v} tests")
            lines.append("")
            status = "✔  ALL PASSED" if failed == 0 and total > 0 else (
                f"✖  {failed} FAILED" if failed > 0 else "  No tests found")
            lines.append(f"  Total: {passed} / {total}  {status}")
            self.val_tests_label.setText("\n".join(lines))
        except Exception as e:
            self.val_tests_label.setText(f"  Could not run pytest:\n  {e}")

        # ── 2. Mathematical Consistency ──────────────────────────────────
        try:
            from models.dh_model    import DHModel
            from kinematics.forward import fk_dh, fk_poe
            from kinematics.jacobian_validation import validate

            robot = self.robot
            # DH vs PoE check (YouBot only has both models)
            dh  = DHModel()
            mdh_ok = False
            pos_err_max = np.nan
            try:
                q_test = np.zeros(robot.n_joints) if robot.n_joints == 5 else None
                if q_test is not None:
                    T_dh  = fk_dh(dh, np.zeros(5))
                    T_poe = fk_poe(robot.M, robot.Slist, np.zeros(5))
                    pos_err_max = float(np.linalg.norm(T_dh[:3,3] - T_poe[:3,3]))
                    mdh_ok = True
            except Exception:
                pass

            # Jacobian validation
            jac_result = validate(robot, n_configs=50, tol=1e-4, verbose=False)

            lines = []
            if mdh_ok:
                tick = "\u2714" if pos_err_max < 1e-5 else "\u2716"
                lines.append(f"  DH \u2194 PoE position error (home):")
                lines.append(f"    {tick}  {pos_err_max:.3e} m")
            else:
                lines.append(f"  DH \u2194 PoE:  N/A for {robot.name}")
            lines.append("")
            jac_tick = "\u2714" if jac_result['passed'] else "\u2716"
            lines.append(f"  Jacobian (analytical vs numerical):")
            lines.append(f"    Max error : {jac_result['max_error']:.3e}  {jac_tick}")
            lines.append(f"    Mean error: {jac_result['mean_error']:.3e}")
            lines.append(f"    Configs   : {jac_result['n_configs']}  tol={jac_result['tolerance']:.1e}")
            self.val_math_label.setText("\n".join(lines))
        except Exception as e:
            self.val_math_label.setText(f"  Validation error:\n  {e}")

        # ── 3. Benchmark ─────────────────────────────────────────────────
        try:
            robot = self.robot
            N = 200

            t0 = time.perf_counter()
            for _ in range(N):
                fk_poe(robot.M, robot.Slist, np.zeros(robot.n_joints))
            fk_ms = (time.perf_counter() - t0) / N * 1000

            from kinematics.jacobian import jacob_poe_space
            t0 = time.perf_counter()
            for _ in range(N):
                jacob_poe_space(robot.Slist, np.zeros(robot.n_joints))
            jac_ms = (time.perf_counter() - t0) / N * 1000

            from analysis.workspace import generate_workspace_data
            ws_n = 2000
            t0 = time.perf_counter()
            generate_workspace_data(robot, ws_n)
            ws_s = time.perf_counter() - t0

            lines = [
                f"  Forward Kinematics : {fk_ms:.3f} ms / eval",
                f"  Jacobian           : {jac_ms:.3f} ms / eval",
                f"  Workspace ({ws_n:,} pts): {ws_s:.2f} s",
            ]
            self.val_bench_label.setText("\n".join(lines))
        except Exception as e:
            self.val_bench_label.setText(f"  Benchmark error:\n  {e}")


    def _on_joint_input_change(self):
        for i in range(self.robot.n_joints):
            is_R = self.robot.joint_types[i] == 'R'
            val_ui = float(self.joint_inputs[i].value())
            val_rad = np.deg2rad(val_ui) if is_R else val_ui
            val = float(np.clip(val_rad, self.robot.q_min[i], self.robot.q_max[i]))
            self.current_q[i] = val
        self._update_robot()

    def _on_vis_toggle(self):
        self.plotter.show_frames          = self.cb_frames.isChecked()
        self.plotter.show_screw_axes      = self.cb_screws.isChecked()
        self.plotter.show_jacobian_vecs   = self.cb_jac_vecs.isChecked()
        self.plotter.show_manip_ellipsoid = self.cb_ellipsoid.isChecked()
        self.plotter.show_path_trace      = self.cb_path.isChecked()
        self._update_robot()

    def _on_theme_change(self, text):
        theme = 'dark' if text == "Dark Mode" else 'light'
        self.plotter.set_theme(theme)
        self.canvas.draw_idle()

    def _on_ws_vis_toggle(self):
        self.plotter.show_workspace       = self.cb_ws.isChecked()
        self.plotter.show_reachability    = self.cb_reach.isChecked()
        self.plotter.show_singularity_map = self.cb_sing.isChecked()
        self._redraw_ws_overlays()
        self.canvas.draw_idle()

    def _canvas_click(self, event):
        # Middle click (2) for IK drag to not conflict with Right click (3) native zoom
        if event.button == 2:
            self._dragging = True

    def _canvas_release(self, event):
        self._dragging = False

    def _canvas_drag(self, event):
        if not self._dragging or event.xdata is None:
            return
        try:
            az = np.deg2rad(self.ax.azim)
            x  = event.xdata * np.cos(az)
            y  = event.xdata * np.sin(az)
            z  = float(self.ik_inputs["Z"].text())
            self.ik_inputs["X"].setText("%.3f" % x)
            self.ik_inputs["Y"].setText("%.3f" % y)
            self.solve_ik()
        except Exception:
            pass

    def _canvas_scroll(self, event):
        if event.button == 'up':
            scale_factor = 0.9  # Zoom in
        elif event.button == 'down':
            scale_factor = 1.1  # Zoom out
        else:
            return

        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        zlim = self.ax.get_zlim()

        # Scale limits around their center to zoom
        x_c = (xlim[0] + xlim[1]) / 2
        y_c = (ylim[0] + ylim[1]) / 2
        z_c = (zlim[0] + zlim[1]) / 2

        x_w = (xlim[1] - xlim[0]) * scale_factor
        y_w = (ylim[1] - ylim[0]) * scale_factor
        z_w = (zlim[1] - zlim[0]) * scale_factor

        self.ax.set_xlim([x_c - x_w / 2, x_c + x_w / 2])
        self.ax.set_ylim([y_c - y_w / 2, y_c + y_w / 2])
        self.ax.set_zlim([z_c - z_w / 2, z_c + z_w / 2])
        
        self.canvas.draw_idle()

    # =======================================================================
    # CORE UPDATE
    # =======================================================================

    def _update_robot(self):
        try:
            self.plotter.plot_robot(self.robot, self.current_q)
            self._update_fk_label()
        except Exception as e:
            log.error("plot_robot failed for %s: %s", self.robot.name, e)
            QMessageBox.critical(self, "Visualization Error",
                                 f"Could not draw {self.robot.name}:\n{e}")
        self.canvas.draw_idle()

    def _update_fk_label(self):
        T = fk_poe(self.robot.M, self.robot.Slist, self.current_q)
        p = T[:3, 3]
        roll, pitch, yaw = rot_to_rpy(T[:3, :3])
        collision = check_basic_collisions(self.robot, self.current_q)
        clear = "clear" if not collision.collides else "; ".join(collision.messages[:2])
        self.fk_label.setText(
            "X: %+.4f  Y: %+.4f  Z: %+.4f\n"
            "Roll: %+.1f deg  Pitch: %+.1f deg  Yaw: %+.1f deg\n"
            "Clearance: %s  (%.3f m)" % (
                p[0], p[1], p[2],
                np.rad2deg(roll), np.rad2deg(pitch), np.rad2deg(yaw),
                clear, collision.min_clearance
            )
        )

    # =======================================================================
    # IK & ANIMATION
    # =======================================================================

    def _get_target_T(self):
        try:
            x   = float(self.ik_inputs["X"].text())
            y   = float(self.ik_inputs["Y"].text())
            z   = float(self.ik_inputs["Z"].text())
            r   = float(self.ik_inputs["Roll"].text())
            p   = float(self.ik_inputs["Pitch"].text())
            yaw = float(self.ik_inputs["Yaw"].text())
            T = np.eye(4)
            T[:3, :3] = rpy_to_rot(r, p, yaw)
            T[:3, 3]  = [x, y, z]
            return T
        except ValueError:
            QMessageBox.warning(self, "Input Error",
                                "All Cartesian fields must be numeric.")
            return None

    def _ik_solve_for(self, T_sd, show_feedback=True):
        q_sol, ok, info = solve_natural_ik(
            self.robot, T_sd, self.current_q.copy(),
            ev=0.006, eomg=0.45, collision_check=True
        )
        log.info(
            "IK solved (ok=%s, pos_err=%.4f, collision=%s): %s",
            ok,
            info["position_error"],
            info["collision"].collides,
            np.round(q_sol, 4),
        )
        if info["collision"].collides:
            if show_feedback:
                QMessageBox.warning(
                    self,
                    "IK Blocked",
                    "No collision-free posture was found for that target.\n\n"
                    + "\n".join(info["collision"].messages[:3]),
                )
            return self.current_q.copy(), False
        if not ok and show_feedback:
            QMessageBox.warning(
                self,
                "Closest IK Pose",
                "A safe posture was found, but the target is outside the "
                "comfortable solve tolerance.\n\n"
                "Position error: %.3f m" % info["position_error"],
            )
        return q_sol, ok

    def _set_joint_inputs(self, q):
        for i in range(self.robot.n_joints):
            is_R = self.robot.joint_types[i] == 'R'
            val_ui = float(np.rad2deg(q[i]) if is_R else q[i])
            self.joint_inputs[i].blockSignals(True)
            self.joint_inputs[i].setValue(val_ui)
            self.current_q[i] = float(q[i])
            self.joint_inputs[i].blockSignals(False)

    def solve_ik(self):
        T_sd = self._get_target_T()
        if T_sd is None:
            return
        q_sol, _ = self._ik_solve_for(T_sd, show_feedback=not self._dragging)
        self._set_joint_inputs(q_sol)
        self._update_robot()

    def start_animation(self):
        T_sd = self._get_target_T()
        if T_sd is None:
            return
        q_f, ok = self._ik_solve_for(T_sd)
        if not ok:
            return
        n   = self.traj_steps_spin.value()
        tf  = self.traj_time_spin.value()
        traj, _ = cubic_trajectory(self.current_q.copy(), q_f, tf=tf,
                                    num_points=n)
        blocked = []
        for i, q in enumerate(traj):
            result = check_basic_collisions(self.robot, q)
            if result.collides:
                blocked.append((i, result))
                break
        if blocked:
            step, result = blocked[0]
            QMessageBox.warning(
                self,
                "Trajectory Blocked",
                "The planned path enters a collision zone at step %d.\n\n%s"
                % (step, "\n".join(result.messages[:3])),
            )
            return
        self.anim_trajectory = list(traj)
        self.anim_index      = 0
        interval_ms = max(20, int(tf / n * 1000))
        log.info("Animation started: %d steps, %.1f s", n, tf)
        self.anim_timer.start(interval_ms)

    def _anim_step(self):
        if self.anim_index >= len(self.anim_trajectory):
            self.anim_timer.stop()
            log.info("Animation complete")
            return
        q = self.anim_trajectory[self.anim_index]
        self._set_joint_inputs(q)
        self._update_robot()
        self.anim_index += 1

    # =======================================================================
    # WORKSPACE GENERATION (background thread)
    # =======================================================================

    def _generate_workspace(self):
        n = self.ws_samples_spin.value()
        self.ws_progress.setVisible(True)
        sigs   = _WsSignals()
        sigs.finished.connect(self._ws_ready)
        worker = _WsWorker(self.robot, n, sigs)
        log.info("Workspace generation started: %d samples", n)
        worker.start()

    def _ws_ready(self, points, manip, min_sv):
        self._ws_points = points
        self._ws_manip  = manip
        self._ws_min_sv = min_sv
        self.ws_progress.setVisible(False)
        self._redraw_ws_overlays()
        self.canvas.draw_idle()
        log.info("Workspace ready: %d points", len(points))
        QMessageBox.information(self, "Workspace Ready",
                                "Generated %d workspace points." % len(points))

    def _redraw_ws_overlays(self):
        if self._ws_points is None:
            return
        self.plotter.draw_workspace_cloud(
            self._ws_points,
            self._ws_manip if self.plotter.show_workspace else None)
        if self.plotter.show_reachability:
            med = np.median(self._ws_manip)
            r   = self._ws_points[self._ws_manip >= med]
            ur  = self._ws_points[self._ws_manip <  med]
            self.plotter.draw_reachability_map(r, ur)
        else:
            self.plotter.draw_reachability_map(
                np.zeros((0, 3)), np.zeros((0, 3)))
        self.plotter.draw_singularity_map(self._ws_points, self._ws_min_sv)

    # =======================================================================
    # ROBOT CONFIGURATION
    # =======================================================================

    def apply_configuration(self):
        try:
            lengths = [sb.value() for sb in self.len_inputs]
            q_mins_ui = [sb.value() for sb in self.min_inputs]
            q_maxs_ui = [sb.value() for sb in self.max_inputs]
            
            q_mins = []
            q_maxs = []
            for i in range(self.robot.n_joints):
                is_R = self.robot.joint_types[i] == 'R'
                q_mins.append(float(np.deg2rad(q_mins_ui[i]) if is_R else q_mins_ui[i]))
                q_maxs.append(float(np.deg2rad(q_maxs_ui[i]) if is_R else q_maxs_ui[i]))
                
            self.robot.update_params(lengths, q_mins, q_maxs)
            if hasattr(self.robot, 'dh_table'):
                pass
            for i in range(self.robot.n_joints):
                self.joint_inputs[i].setMinimum(float(q_mins_ui[i]))
                self.joint_inputs[i].setMaximum(float(q_maxs_ui[i]))
            self._ws_points = self._ws_manip = self._ws_min_sv = None
            self._update_robot()
            log.info("Configuration applied: lengths=%s", lengths)
            QMessageBox.information(self, "Applied",
                                    "Robot parameters updated successfully.")
        except Exception as e:
            log.error("apply_configuration failed: %s", e)
            QMessageBox.critical(self, "Error", str(e))

    def _reset_config(self):
        clean = self.robots[self.robot_combo.currentText()].__class__()
        for i, sb in enumerate(self.len_inputs):
            sb.setValue(clean.link_lengths[i])
        for i in range(self.robot.n_joints):
            is_R = self.robot.joint_types[i] == 'R'
            self.min_inputs[i].setValue(float(np.rad2deg(clean.q_min[i]) if is_R else clean.q_min[i]))
            self.max_inputs[i].setValue(float(np.rad2deg(clean.q_max[i]) if is_R else clean.q_max[i]))
        self.apply_configuration()

    # =======================================================================
    # ANALYSIS REPORT & BENCHMARK
    # =======================================================================

    def generate_report(self):
        if not self.anim_trajectory:
            QMessageBox.warning(self, "No Trajectory",
                                "Run an animation first.")
            return
        fn, _ = QFileDialog.getSaveFileName(
            self, "Save Analysis Report", "analysis_report.txt",
            "Text Files (*.txt)")
        if not fn:
            return
        report = AnalysisReport(self.robot)
        report.add_robot_summary(self.current_model)
        report.add_pose_analysis(self.current_q)
        report.add_trajectory_analysis(self.anim_trajectory)
        if self._ws_points is not None:
            report.add_workspace_stats(
                self._ws_points, self._ws_manip, self._ws_min_sv)
        report.save(fn)
        log.info("Analysis report saved: %s", fn)
        QMessageBox.information(self, "Saved",
                                "Analysis report saved to:\n%s" % fn)

    def _clear_path(self):
        self.plotter.clear_path_trace()
        self._update_robot()

    def run_benchmark(self):
        suite = BenchmarkSuite(self.robot)
        QMessageBox.information(self, "Benchmarking",
                                "Running FK x1000, Jacobian x1000, IK x50.\n"
                                "This may take a few seconds.")
        suite.run_all(fk_n=1000, jac_n=1000, ik_n=50, ws_n=2000)
        summary = suite.summary()
        log.info("Benchmark:\n%s", summary)
        QMessageBox.information(self, "Benchmark Results", summary)

    # =======================================================================
    # EXPORT
    # =======================================================================

    def get_kinematic_matrix(self):
        if self.current_model == "DH" and hasattr(self.robot, "dh_table"):
            return fk_dh(self.robot.dh_table(self.current_q))
        elif self.current_model == "MDH" and hasattr(self.robot, "mdh_table"):
            return fk_mdh(self.robot.mdh_table(self.current_q))
        return fk_poe(self.robot.M, self.robot.Slist, self.current_q)

    def export_t(self):
        self._save_mat(self.get_kinematic_matrix(), "kinematic_matrix")

    def export_j(self):
        J = jacob_poe_space(self.robot.Slist, self.current_q)
        self._save_mat(J, "jacobian_matrix")

    def export_d(self):
        from dynamics.mass_matrix import mass_matrix
        self._save_mat(mass_matrix(self.robot, self.current_q), "dynamic_matrix")

    def export_workspace(self):
        if self._ws_points is None:
            QMessageBox.warning(self, "No Data",
                                "Generate workspace first (Visualization tab).")
            return
        self._save_mat(self._ws_points, "workspace_points")

    def export_manip(self):
        if self._ws_manip is None:
            QMessageBox.warning(self, "No Data",
                                "Generate workspace first (Visualization tab).")
            return
        data = np.column_stack(
            [self._ws_points, self._ws_manip, self._ws_min_sv])
        self._save_mat(data, "manipulability_map")

    def _save_mat(self, mat, name):
        fn, _ = QFileDialog.getSaveFileName(
            self, "Save Matrix", name,
            "CSV (*.csv);;NumPy (*.npy);;Text (*.txt)")
        if fn:
            if fn.endswith(".npy"):
                np.save(fn, mat)
            elif fn.endswith(".csv"):
                np.savetxt(fn, mat, delimiter=",")
            else:
                np.savetxt(fn, mat)
            log.info("Exported %s -> %s", name, fn)



    # =======================================================================
    # DYNAMIC UI BUILDERS
    # =======================================================================

    def _clear_layout(self, layout):
        if layout is not None:
            while layout.count():
                child = layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()
                elif child.layout():
                    self._clear_layout(child.layout())

    def _build_joint_inputs(self):
        self._clear_layout(self.joint_inputs_layout)
        self.joint_inputs = []
        for i in range(self.robot.n_joints):
            row = QHBoxLayout()
            is_R = self.robot.joint_types[i] == 'R'
            unit = "deg" if is_R else "m"
            lbl = QLabel(f"q{i+1}:")
            lbl.setMinimumWidth(30)
            
            sb = QDoubleSpinBox()
            q_min_ui = float(np.rad2deg(self.robot.q_min[i]) if is_R else self.robot.q_min[i])
            q_max_ui = float(np.rad2deg(self.robot.q_max[i]) if is_R else self.robot.q_max[i])
            sb.setRange(q_min_ui, q_max_ui)
            sb.setDecimals(2 if is_R else 3)
            sb.setSingleStep(1.0 if is_R else 0.01)
            sb.setSuffix(f" {unit}")
            sb.setValue(0.0)
            sb.valueChanged.connect(self._on_joint_input_change)
            
            self.joint_inputs.append(sb)
            row.addWidget(lbl)
            row.addWidget(sb)
            self.joint_inputs_layout.addLayout(row)

    def _build_config_inputs(self):
        self._clear_layout(self.lengths_layout)
        self._clear_layout(self.limits_layout)
        self.len_inputs = []
        self.min_inputs = []
        self.max_inputs = []

        # Lengths
        for i, d in enumerate(self.robot.link_lengths):
            sb = QDoubleSpinBox()
            sb.setRange(0.01, 2.0)
            sb.setDecimals(4)
            sb.setSingleStep(0.005)
            sb.setSuffix(" m")
            sb.setValue(d)
            self.len_inputs.append(sb)
            self.lengths_layout.addRow(f"L{i+1}", sb)

        # Limits
        for i in range(self.robot.n_joints):
            is_R = self.robot.joint_types[i] == 'R'
            unit = "deg" if is_R else "m"
            
            sb_min = QDoubleSpinBox()
            sb_min.setRange(-360 if is_R else -1.0, 0)
            sb_min.setDecimals(2 if is_R else 3)
            sb_min.setSuffix(f" {unit}")
            sb_min.setValue(float(np.rad2deg(self.robot.q_min[i]) if is_R else self.robot.q_min[i]))
            
            sb_max = QDoubleSpinBox()
            sb_max.setRange(0, 360 if is_R else 1.0)
            sb_max.setDecimals(2 if is_R else 3)
            sb_max.setSuffix(f" {unit}")
            sb_max.setValue(float(np.rad2deg(self.robot.q_max[i]) if is_R else self.robot.q_max[i]))
            
            self.min_inputs.append(sb_min)
            self.max_inputs.append(sb_max)
            
            rw  = QWidget()
            rl2 = QHBoxLayout(rw)
            rl2.setContentsMargins(0, 0, 0, 0)
            rl2.addWidget(QLabel("Min:"))
            rl2.addWidget(sb_min)
            rl2.addWidget(QLabel("Max:"))
            rl2.addWidget(sb_max)
            self.limits_layout.addRow(f"q{i+1}", rw)

    def _on_robot_change(self, text):
        if text not in self.robots: return
        self.robot = self.robots[text]
        self.poe = self.robot
        self.current_q = np.zeros(self.robot.n_joints)
        
        # Determine available kinematic models
        available = ["PoE"]
        if hasattr(self.robot, "dh_table"): available.append("DH")
        if hasattr(self.robot, "mdh_table"): available.append("MDH")
        
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(available)
        self.model_combo.blockSignals(False)
        self.current_model = available[0]
        
        # Clear workspace memory
        self._ws_points = self._ws_manip = self._ws_min_sv = None
        self.plotter.clear_path_trace()
        self.anim_trajectory = []
        
        # Rebuild UI
        self._build_joint_inputs()
        self._build_config_inputs()
        self._update_robot()
        log.info(f"Robot switched to {self.robot.name}")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
