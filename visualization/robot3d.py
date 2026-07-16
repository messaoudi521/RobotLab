import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from kinematics.screw_theory import MatrixExp6, VecTose3
from kinematics.forward import fk_poe
from kinematics.jacobian import jacob_poe_space
from analysis.dexterity import manipulability_index


# ── helpers ──────────────────────────────────────────────────────────────────

def _get_all_frame_transforms(poe_model, thetalist):
    """
    Returns the SE(3) transform for every frame (base + n joints + tool tip)
    in the space frame, where n = poe_model.n_joints. Works for any
    RobotModel-compatible object (YouBotArm, Scara4D, Planar3R, ...) via the
    generic n_joints / Slist / home_T / joint_positions_home interface --
    not just a fixed 5-DOF arm with L1..L5 attributes.

    Positions and frame orientations are both expressed in DISPLAY space,
    i.e. with poe_model.display_mount applied (identity for most robots --
    see RobotModel.display_mount). This is cosmetic only: it never touches
    Slist/home_T, so FK/IK/Jacobian and dh_table/mdh_table are unaffected.

    Index 0 = base, 1..n = joint frames, n+1 = tool tip.
    """
    n = poe_model.n_joints
    R_mount = poe_model.display_mount

    joint_home = np.asarray(poe_model.joint_positions_home, dtype=float)  # (n, 3)
    tip_home   = np.asarray(poe_model.home_T, dtype=float)[:3, 3]         # (3,)
    home_pts   = np.vstack([[0.0, 0.0, 0.0], joint_home, tip_home])       # (n+2, 3)

    # Cumulative products of exponentials: Ts_cum[i] = e^[S1]θ1 ... e^[Si]θi
    Ts_cum = [np.eye(4)]
    T = np.eye(4)
    for i in range(n):
        T = T @ MatrixExp6(VecTose3(poe_model.Slist[:, i] * thetalist[i]))
        Ts_cum.append(T.copy())

    # frame_transforms[k] is the orientation paired with home_pts[k]:
    #   k = 0      -> Ts_cum[0]   (base, identity)
    #   k = 1..n   -> Ts_cum[k-1] (joint k's own axis point -- unmoved by
    #                              joint k's own motion, only by joints before it)
    #   k = n + 1  -> Ts_cum[n]   (tool tip -- moved by every joint)
    frame_transforms = [Ts_cum[0]] + [Ts_cum[k - 1] for k in range(1, n + 1)] + [Ts_cum[n]]

    joint_positions = []
    frame_transforms_disp = []
    for k, Tk in enumerate(frame_transforms):
        p_h = np.append(home_pts[k], 1.0)
        joint_positions.append(R_mount @ (Tk @ p_h)[:3])
        Tk_disp = Tk.copy()
        Tk_disp[:3, :3] = R_mount @ Tk[:3, :3]
        frame_transforms_disp.append(Tk_disp)

    return frame_transforms_disp, np.array(joint_positions)


def _manipulability_ellipsoid_axes(J, center, scale=0.05):
    """
    Returns (U, s) for drawing the 3D velocity-manipulability ellipsoid.
    Restricts to the linear velocity rows of J (first 3 rows).
    """
    Jv = J[:3, :]
    JJT = Jv @ Jv.T
    vals, vecs = np.linalg.eigh(JJT)
    vals = np.maximum(vals, 0)
    radii = np.sqrt(vals) * scale
    return vecs, radii, center


def _ellipsoid_surface(center, evecs, radii, n=16):
    """Parametric surface of the manipulability ellipsoid."""
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = radii[0] * np.outer(np.cos(u), np.sin(v))
    y = radii[1] * np.outer(np.sin(u), np.sin(v))
    z = radii[2] * np.outer(np.ones_like(u), np.cos(v))
    pts = np.array([x.ravel(), y.ravel(), z.ravel()])
    pts_rot = evecs @ pts
    X = pts_rot[0].reshape(n, n) + center[0]
    Y = pts_rot[1].reshape(n, n) + center[1]
    Z = pts_rot[2].reshape(n, n) + center[2]
    return X, Y, Z


# ── main plotter class ────────────────────────────────────────────────────────

class Robot3DPlotter:
    """
    Comprehensive 3D plotter for a 5-DOF PoE robot.
    All overlay layers are stored as artist references so they can be
    cleared / re-drawn efficiently without a full axes reset.
    """

    # vis flags (toggled by GUI checkboxes)
    show_workspace       = False
    show_reachability    = False
    show_manip_ellipsoid = False
    show_singularity_map = False
    show_frames          = False
    show_screw_axes      = False
    show_jacobian_vecs   = False
    show_path_trace      = True

    # cached data
    _ws_scatter          = None
    _reach_scatter       = None
    _sing_scatter        = None
    _ellipsoid_surf      = None
    _frame_artists       = []
    _screw_artists       = []
    _jac_artists         = []
    _display_mount       = np.eye(3)

    def __init__(self, ax, fig):
        self.ax  = ax
        self.fig = fig

        # primary robot line
        self.robot_line, = ax.plot([], [], [], 'o-',
                                   lw=5, markersize=10,
                                   color='#2979FF', solid_capstyle='round',
                                   zorder=5)
        # end-effector path trace
        self.ee_path_pts: list[np.ndarray] = []
        self.ee_path_line, = ax.plot([], [], [],
                                     '--', lw=1.5, color='#FF6F00',
                                     alpha=0.7, zorder=4)

        self._style_axes()

    # ── axes styling ──────────────────────────────────────────────────────────

    def _style_axes(self):
        ax = self.ax
        ax.set_xlim([-0.5, 0.5])
        ax.set_ylim([-0.5, 0.5])
        ax.set_zlim([0.0, 0.8])
        ax.set_xlabel('X (m)', labelpad=6)
        ax.set_ylabel('Y (m)', labelpad=6)
        ax.set_zlabel('Z (m)', labelpad=6)
        ax.set_title("5-DOF KUKA youBot Simulation", pad=10, fontsize=11)
        self.set_theme('dark')

    def set_theme(self, theme):
        ax = self.ax
        if theme == 'dark':
            bg_ax = '#1a1a2e'
            bg_fig = '#12121f'
            fg = 'white'
        else:
            bg_ax = '#f5f5f5'
            bg_fig = '#ffffff'
            fg = 'black'
            
        try:
            ax.set_facecolor(bg_ax)
            self.fig.patch.set_facecolor(bg_fig)
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            
            # Update text colors
            ax.xaxis.label.set_color(fg)
            ax.yaxis.label.set_color(fg)
            ax.zaxis.label.set_color(fg)
            ax.title.set_color(fg)
            
            # Update tick colors
            ax.tick_params(colors=fg)
            
            # For 3D axes, pane colors and grid lines might need special care
            ax.xaxis.pane.set_edgecolor(fg)
            ax.yaxis.pane.set_edgecolor(fg)
            ax.zaxis.pane.set_edgecolor(fg)
        except Exception:
            pass

    # ── core: draw robot ──────────────────────────────────────────────────────

    def plot_robot(self, poe_model, thetalist):
        """
        Draws links, joints, and all active overlays.
        Returns joint positions array (6, 3).
        """
        Ts, pts = _get_all_frame_transforms(poe_model, thetalist)
        self._display_mount = poe_model.display_mount

        # robot skeleton
        self.robot_line.set_data(pts[:, 0], pts[:, 1])
        self.robot_line.set_3d_properties(pts[:, 2])

        # end-effector path
        if self.show_path_trace:
            self.ee_path_pts.append(pts[-1].copy())
            if len(self.ee_path_pts) > 500:
                self.ee_path_pts = self.ee_path_pts[-500:]
            trail = np.array(self.ee_path_pts)
            self.ee_path_line.set_data(trail[:, 0], trail[:, 1])
            self.ee_path_line.set_3d_properties(trail[:, 2])
        else:
            self.ee_path_line.set_data([], [])
            self.ee_path_line.set_3d_properties([])

        # coordinate frames
        self._clear_artists(self._frame_artists)
        self._frame_artists = []
        if self.show_frames:
            for i, T in enumerate(Ts):
                # Build a corrected transform: orientation from PoE product,
                # origin from the actual physical joint position (pts[i])
                T_draw = T.copy()
                T_draw[:3, 3] = pts[i]
                self._frame_artists += self._draw_frame(T_draw, scale=0.04)

        # PoE screw axes
        self._clear_artists(self._screw_artists)
        self._screw_artists = []
        if self.show_screw_axes:
            self._draw_screw_axes(poe_model, pts)

        # Jacobian velocity vectors
        self._clear_artists(self._jac_artists)
        self._jac_artists = []
        if self.show_jacobian_vecs:
            J = jacob_poe_space(poe_model.Slist, thetalist)
            J_disp = J.copy()
            J_disp[:3, :] = self._display_mount @ J[:3, :]
            self._draw_jacobian_vectors(pts[-1], J_disp)

        # manipulability ellipsoid
        if self._ellipsoid_surf is not None:
            try:
                self._ellipsoid_surf.remove()
            except Exception:
                pass
            self._ellipsoid_surf = None
        if self.show_manip_ellipsoid:
            J = jacob_poe_space(poe_model.Slist, thetalist)
            J_disp = J.copy()
            J_disp[:3, :] = self._display_mount @ J[:3, :]
            evecs, radii, _ = _manipulability_ellipsoid_axes(J_disp, pts[-1])
            X, Y, Z = _ellipsoid_surface(pts[-1], evecs, radii)
            self._ellipsoid_surf = self.ax.plot_surface(
                X, Y, Z, alpha=0.35, color='#00E5FF', zorder=6)

        return pts

    # ── overlay: coordinate frames ────────────────────────────────────────────

    def _draw_frame(self, T, scale=0.04):
        """Draw X(r), Y(g), Z(b) axes of frame T."""
        o = T[:3, 3]
        artists = []
        colors = ['red', 'lime', 'dodgerblue']
        for i, c in enumerate(colors):
            d = T[:3, i] * scale
            a = self.ax.quiver(*o, *d, color=c, linewidth=1.5,
                               arrow_length_ratio=0.35, zorder=7)
            artists.append(a)
        return artists

    # ── overlay: screw axes ───────────────────────────────────────────────────

    def _draw_screw_axes(self, poe_model, joint_pts):
        L = 0.06
        R_mount = poe_model.display_mount
        for i in range(poe_model.n_joints):
            S = poe_model.Slist[:, i]
            omega = R_mount @ S[:3]
            origin = joint_pts[i + 1]
            if np.linalg.norm(omega) < 1e-6:
                continue
            omega_n = omega / np.linalg.norm(omega)
            tip = origin + omega_n * L
            a = self.ax.quiver(*origin, *(tip - origin),
                               color='magenta', linewidth=1.5,
                               arrow_length_ratio=0.3, zorder=8)
            self._screw_artists.append(a)

    # ── overlay: Jacobian velocity vectors ────────────────────────────────────

    def _draw_jacobian_vectors(self, ee_pos, J):
        """Draw the linear-velocity columns of J as arrows at the end-effector."""
        colors = ['#FF4081', '#FFAB40', '#69F0AE', '#40C4FF', '#EA80FC']
        scale = 0.08
        for col in range(min(5, J.shape[1])):
            v = J[:3, col]
            n = np.linalg.norm(v)
            if n < 1e-6:
                continue
            v_n = v / n * scale
            a = self.ax.quiver(*ee_pos, *v_n,
                               color=colors[col], linewidth=1.2,
                               arrow_length_ratio=0.25, zorder=9,
                               label=f'J_v{col+1}')
            self._jac_artists.append(a)

    # ── overlay: workspace cloud ──────────────────────────────────────────────

    def draw_workspace_cloud(self, points, manipulabilities=None):
        if self._ws_scatter is not None:
            try:
                self._ws_scatter.remove()
            except Exception:
                pass
        if not self.show_workspace:
            self._ws_scatter = None
            return
        points = points @ self._display_mount.T
        if manipulabilities is not None:
            m = np.array(manipulabilities)
            m_norm = (m - m.min()) / (m.max() - m.min() + 1e-9)
            c = plt.cm.plasma(m_norm)
        else:
            c = '#00BCD4'
        self._ws_scatter = self.ax.scatter(
            points[:, 0], points[:, 1], points[:, 2],
            c=c, s=1.5, alpha=0.4, zorder=1, depthshade=True)

    # ── overlay: reachability map ─────────────────────────────────────────────

    def draw_reachability_map(self, reach_pts, unreach_pts):
        if self._reach_scatter is not None:
            try:
                self._reach_scatter.remove()
            except Exception:
                pass
        if not self.show_reachability:
            self._reach_scatter = None
            return
        reach_pts = np.asarray(reach_pts) @ self._display_mount.T
        unreach_pts = np.asarray(unreach_pts) @ self._display_mount.T if len(unreach_pts) else unreach_pts
        combined = np.vstack([reach_pts, unreach_pts]) if len(unreach_pts) else reach_pts
        colors = (['#00E676'] * len(reach_pts) + ['#FF1744'] * len(unreach_pts)) if len(unreach_pts) else ['#00E676'] * len(reach_pts)
        self._reach_scatter = self.ax.scatter(
            combined[:, 0], combined[:, 1], combined[:, 2],
            c=colors, s=2, alpha=0.35, zorder=1)

    # ── overlay: singularity heat map ────────────────────────────────────────

    def draw_singularity_map(self, points, min_svs):
        if self._sing_scatter is not None:
            try:
                self._sing_scatter.remove()
            except Exception:
                pass
        if not self.show_singularity_map:
            self._sing_scatter = None
            return
        points = points @ self._display_mount.T
        sv = np.array(min_svs)
        sv_norm = np.clip(sv / (sv.max() + 1e-9), 0, 1)
        c = plt.cm.RdYlGn(sv_norm)   # red = near singular, green = dexterous
        self._sing_scatter = self.ax.scatter(
            points[:, 0], points[:, 1], points[:, 2],
            c=c, s=2, alpha=0.45, zorder=1, depthshade=True)

    # ── path trace control ────────────────────────────────────────────────────

    def clear_path_trace(self):
        self.ee_path_pts = []

    # ── utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _clear_artists(lst):
        for a in lst:
            try:
                a.remove()
            except Exception:
                pass
