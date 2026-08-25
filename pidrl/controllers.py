"""Controllers under test.

Fairness matters more than novelty here. A fixed-gain PID with no derivative
filter, no anti-windup and no delay compensation is a straw man, and a reviewer
will say so in one sentence. Every classical baseline below is the version a
competent control engineer would actually deploy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PIDGains:
    kp: float = 1.5
    ki: float = 0.01
    kd: float = 0.5


class PID:
    """Parallel PID with derivative filtering and back-calculation anti-windup."""

    def __init__(self, gains: PIDGains, dt: float, out_limit: float,
                 n_filter: float = 20.0, tt: float | None = None):
        self.g, self.dt, self.lim, self.N = gains, dt, out_limit, n_filter
        self.tt = tt if tt is not None else max(dt, np.sqrt(max(gains.ki, 1e-9) ** -1) * 0.0 + 0.5)
        self.reset()

    def reset(self):
        self.I = 0.0
        self.D = 0.0
        self.e_prev = 0.0

    def __call__(self, e: float, gains: PIDGains | None = None) -> float:
        g = gains or self.g
        dt = self.dt
        # filtered derivative: D = (Td*N/(1+N*dt))*(...)  -> discrete low-pass
        a = g.kd / (g.kd + self.N * dt) if g.kd > 0 else 0.0
        self.D = a * self.D + (1 - a) * g.kd * (e - self.e_prev) / dt
        u_unsat = g.kp * e + self.I + self.D
        u = float(np.clip(u_unsat, -self.lim, self.lim))
        # integrate with back-calculation
        self.I += dt * (g.ki * e + (u - u_unsat) / self.tt)
        self.e_prev = e
        return u


class PathFollowController:
    """Two-loop lateral + heading controller producing (v, omega)."""

    name = "pid_fixed"

    def __init__(self, lat: PIDGains, head: PIDGains, dt: float,
                 v_nom: float = 0.20, omega_max: float = 2.8,
                 curvature_slowdown: float = 0.0):
        self.dt = dt
        self.v_nom = v_nom
        self.omega_max = omega_max
        self.k_slow = curvature_slowdown
        self.pid_lat = PID(lat, dt, omega_max)
        self.pid_head = PID(head, dt, omega_max)

    def reset(self):
        self.pid_lat.reset()
        self.pid_head.reset()

    def gains(self, obs):            # hook overridden by the hybrid controller
        return self.pid_lat.g, self.pid_head.g

    def __call__(self, cte: float, he: float, kappa: float = 0.0, obs=None):
        g_lat, g_head = self.gains(obs)
        # sign: cte is positive when the robot sits to the LEFT of the path, so the
        # corrective yaw rate is negative -> feed -cte to the lateral loop.
        omega = self.pid_lat(-cte, g_lat) + self.pid_head(he, g_head)
        omega = float(np.clip(omega, -self.omega_max, self.omega_max))
        v = self.v_nom / (1.0 + self.k_slow * abs(kappa))
        return v, omega


class SmithPredictorController(PathFollowController):
    """Fixed-gain PID + Smith predictor: the delay-aware classical baseline.

    Without this arm, "PID diverges at 250 ms" is a statement about an
    uncompensated loop, not about PID. With it, the comparison is honest — and
    the hybrid still has to beat it.
    """

    name = "pid_smith"

    def __init__(self, *args, delay_s: float = 0.25, model_error: float = 0.2, **kw):
        super().__init__(*args, **kw)
        self.nd = int(round(delay_s / self.dt))
        self.model_error = model_error
        self.reset()

    def reset(self):
        super().reset()
        self.hist = np.zeros(max(self.nd, 1) + 1)
        self.pred = 0.0

    def __call__(self, cte, he, kappa=0.0, obs=None):
        # internal model: cte_dot ~= v * sin(he) ~= v * he, deliberately imperfect
        v_hat = self.v_nom * (1.0 + self.model_error)
        self.pred += self.dt * v_hat * he
        corrected = cte + (self.pred - self.hist[0])
        self.hist = np.roll(self.hist, -1)
        self.hist[-1] = self.pred
        return super().__call__(corrected, he, kappa, obs)


class HybridRLPID(PathFollowController):
    """PID backbone whose gains are emitted by a policy at every step.

    The policy returns 6 numbers in [-1, 1]; they are mapped multiplicatively
    around the nominal gains inside a bounded box. Bounded gains are what let you
    state a stability envelope, which is the entire selling point of the hybrid.
    """

    name = "hybrid"

    def __init__(self, lat, head, dt, policy=None, gain_range=(0.25, 4.0),
                 rate_limit: float = 0.15, **kw):
        super().__init__(lat, head, dt, **kw)
        self.policy = policy
        self.lo, self.hi = gain_range
        self.rate_limit = rate_limit
        self.nom = (lat, head)
        self.reset()

    def reset(self):
        super().reset()
        self._m = np.ones(6)

    def _scale(self, a: np.ndarray) -> np.ndarray:
        # a in [-1,1] -> log-uniform multiplier in [lo, hi]
        return np.exp(0.5 * (a + 1) * np.log(self.hi / self.lo) + np.log(self.lo))

    def gains(self, obs):
        if self.policy is None or obs is None:
            return self.nom
        a = np.clip(np.asarray(self.policy(obs), float).ravel()[:6], -1, 1)
        m = self._scale(a)
        # rate-limit the multipliers: smooth adaptation, no gain chattering
        self._m += np.clip(m - self._m, -self.rate_limit, self.rate_limit)
        lat = PIDGains(self.nom[0].kp * self._m[0], self.nom[0].ki * self._m[1],
                       self.nom[0].kd * self._m[2])
        head = PIDGains(self.nom[1].kp * self._m[3], self.nom[1].ki * self._m[4],
                        self.nom[1].kd * self._m[5])
        return lat, head


class DirectRLController:
    """End-to-end policy: obs -> (v, omega). The standalone-DRL arm."""

    name = "td3_direct"

    def __init__(self, policy, dt, v_nom=0.20, omega_max=2.8):
        self.policy, self.dt, self.v_nom, self.omega_max = policy, dt, v_nom, omega_max

    def reset(self):
        pass

    def __call__(self, cte, he, kappa=0.0, obs=None):
        a = np.clip(np.asarray(self.policy(obs), float).ravel()[:2], -1, 1)
        v = self.v_nom * (0.5 + 0.5 * (a[0] + 1) / 2 * 1.0)   # in [0.5, 1.0]*v_nom
        return float(v), float(a[1] * self.omega_max)


class ZeroPolicy:
    """Deterministic stand-in used to smoke-test the pipeline without torch."""

    def __call__(self, obs):
        return np.zeros(6)
