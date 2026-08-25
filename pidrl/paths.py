"""Reference paths, arc-length parametrised, with exact cross-track / heading error.

Why arc-length: the original formulation x_ref(t)=t, y_ref(t)=sin(0.5 t) forces the
robot to move at >= 1.0 m/s along x. A TurtleBot3 Burger tops out at 0.22 m/s, so
that path is not trackable by the platform the paper claims to model. Here the path
is a *geometric curve* and the robot's nominal speed is an independent parameter.
"""

from __future__ import annotations

import numpy as np


class Path:
    """Dense polyline with cached arc length, tangent and curvature."""

    def __init__(self, xy: np.ndarray, name: str = "path"):
        self.name = name
        self.xy = np.asarray(xy, dtype=float)
        d = np.diff(self.xy, axis=0)
        seg = np.hypot(d[:, 0], d[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])
        # tangent angle at each sample (central differences)
        gx = np.gradient(self.xy[:, 0], self.s)
        gy = np.gradient(self.xy[:, 1], self.s)
        self.theta = np.arctan2(gy, gx)
        # signed curvature
        ddx = np.gradient(gx, self.s)
        ddy = np.gradient(gy, self.s)
        self.kappa = (gx * ddy - gy * ddx) / np.power(gx**2 + gy**2, 1.5)

    # ------------------------------------------------------------------
    def project(self, x: float, y: float, hint: int | None = None, window: int = 400):
        """Closest sample index + signed cross-track error + heading error basis.

        Signed CTE convention: positive when the robot is to the LEFT of the path
        (standard right-hand rule about +z).
        """
        if hint is None:
            lo, hi = 0, len(self.xy)
        else:
            lo, hi = max(0, hint - window // 4), min(len(self.xy), hint + window)
        seg = self.xy[lo:hi]
        d2 = (seg[:, 0] - x) ** 2 + (seg[:, 1] - y) ** 2
        i = int(np.argmin(d2)) + lo
        th = self.theta[i]
        dx, dy = x - self.xy[i, 0], y - self.xy[i, 1]
        cte = -np.sin(th) * dx + np.cos(th) * dy
        return i, float(cte)

    def lookahead_heading(self, i: int, ld_samples: int) -> float:
        j = min(i + ld_samples, len(self.theta) - 1)
        return float(self.theta[j])


def _resample(x: np.ndarray, y: np.ndarray, ds: float = 0.002) -> np.ndarray:
    d = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(d)])
    s_new = np.arange(0.0, s[-1], ds)
    return np.stack([np.interp(s_new, s, x), np.interp(s_new, s, y)], axis=1)


def sinusoid(length: float = 8.0, amp: float = 0.5, wavelength: float = 4.0) -> Path:
    t = np.linspace(0, length, 20000)
    return Path(_resample(t, amp * np.sin(2 * np.pi * t / wavelength)), "sinusoid")


def figure_eight(a: float = 2.0) -> Path:
    t = np.linspace(0, 2 * np.pi, 20000)
    x = a * np.sin(t)
    y = a * np.sin(t) * np.cos(t)
    return Path(_resample(x, y), "figure_eight")


def square_corners(side: float = 2.5, fillet: float = 0.25) -> Path:
    """Piecewise-linear loop with small filleted corners: a curvature step test."""
    pts = []
    corners = np.array([[0, 0], [side, 0], [side, side], [0, side], [0, 0]], float)
    for k in range(4):
        p0, p1, p2 = corners[k - 1], corners[k], corners[k + 1]
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        v = (p2 - p1) / np.linalg.norm(p2 - p1)
        a_, b_ = p1 - fillet * u, p1 + fillet * v
        pts.append(np.linspace(p0 + fillet * u if k else p0, a_, 400))
        arc = np.linspace(0, 1, 60)[:, None]
        pts.append((1 - arc) ** 2 * a_ + 2 * (1 - arc) * arc * p1 + arc**2 * b_)
    P = np.vstack(pts)
    return Path(_resample(P[:, 0], P[:, 1]), "square_corners")


def clothoid_lane_change(length: float = 8.0, offset: float = 1.0) -> Path:
    t = np.linspace(0, 1, 20000)
    x = length * t
    y = offset * (10 * t**3 - 15 * t**4 + 6 * t**5)  # C2 quintic transition
    return Path(_resample(x, y), "lane_change")


PATHS = {
    "sinusoid": sinusoid,
    "figure_eight": figure_eight,
    "square_corners": square_corners,
    "lane_change": clothoid_lane_change,
}
