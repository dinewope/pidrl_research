"""Rollout engine + Gymnasium environment.

One rollout function is shared by every arm (classical, hybrid, direct RL) so no
controller gets a different simulator, integrator, noise stream or metric. That
single-environment guarantee is the actual contribution of this study; protect it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .controllers import DirectRLController, PathFollowController
from .noise import CONDITIONS, Disturber, NoiseConfig
from .paths import PATHS, Path
from .robot import DiffDriveRobot, RobotParams


@dataclass
class SimConfig:
    path: str = "sinusoid"
    horizon_s: float = 60.0
    v_nom: float = 0.20
    lane_half_width: float = 0.20
    lookahead_s: float = 0.5
    diverge_thresh: float = 1.0
    robot: RobotParams = field(default_factory=RobotParams)


OBS_DIM = 10


def build_obs(cte, he, kappa, v, omega, cte_prev, he_prev, dt, delay_hat, hist):
    """Observation shared by hybrid and direct policies.

    Includes an explicit delay estimate and the last two commanded omegas.
    Giving the agent its own action history is the standard, cheap fix for
    partial observability under latency; withholding it and then reporting that
    'DRL fails under delay' is a strawman a reviewer will call out.
    """
    return np.array([
        cte / 0.2, he / np.pi, kappa * 0.5, v / 0.26, omega / 2.8,
        (cte - cte_prev) / dt / 1.0, (he - he_prev) / dt / 5.0,
        delay_hat / 0.25, hist[0] / 2.8, hist[1] / 2.8,
    ], dtype=np.float32)


def rollout(controller, cfg: SimConfig, noise: NoiseConfig, seed: int,
            record_traj: bool = False):
    rng = np.random.default_rng(seed)
    path: Path = PATHS[cfg.path]()
    robot = DiffDriveRobot(cfg.robot)
    dt = cfg.robot.dt
    dist = Disturber(noise, dt, cfg.lane_half_width, rng)

    # small random initial offset so results are not a single deterministic story
    robot.reset(path.xy[0, 0], path.xy[0, 1] + rng.normal(0, 0.02),
                path.theta[0] + rng.normal(0, 0.05))
    if hasattr(controller, "reset"):
        controller.reset()

    n = int(cfg.horizon_s / dt)
    ld = max(1, int(cfg.v_nom * cfg.lookahead_s / 0.002))
    hint = 0
    cte_prev = he_prev = 0.0
    hist = np.zeros(2)
    log = {k: [] for k in ("t", "cte", "cte_true", "he", "omega", "v", "saturated")}
    traj = []
    completed = True

    for k in range(n):
        t = k * dt
        z = dist.measure(robot.state, t)
        hint, cte = path.project(z[0], z[1], hint)
        kappa = float(path.kappa[hint])
        th_ref = path.lookahead_heading(hint, ld)
        he = float(np.arctan2(np.sin(th_ref - z[2]), np.cos(th_ref - z[2])))

        obs = build_obs(cte, he, kappa, 0.5 * (robot.vL + robot.vR),
                        (robot.vR - robot.vL) / cfg.robot.wheelbase,
                        cte_prev, he_prev, dt, noise.sensor_delay_s, hist)
        v, omega = controller(cte, he, kappa, obs)
        vL, vR = DiffDriveRobot.to_wheels(v, omega, cfg.robot.wheelbase)
        cmd = dist.actuate(np.array([vL, vR]))
        sat = float(max(abs(cmd[0]), abs(cmd[1])) >= cfg.robot.v_wheel_max - 1e-9)
        robot.step(cmd[0], cmd[1], dist.slip())

        hist[1] = hist[0]
        hist[0] = omega
        cte_prev, he_prev = cte, he

        # ground-truth error: ALL metrics are computed on this, never on the
        # noisy measurement. Scoring the measurement rewards a controller for the
        # sensor's noise instead of for its own behaviour.
        hint_t, true_cte = path.project(robot.x, robot.y, hint)
        for key, val in (("t", t), ("cte", cte), ("cte_true", true_cte), ("he", he),
                         ("omega", omega), ("v", v), ("saturated", sat)):
            log[key].append(val)
        if record_traj:
            traj.append((robot.x, robot.y))

        if abs(true_cte) > cfg.diverge_thresh * 2.5:
            completed = False
            break
        if path.s[hint] > path.length - 0.05:
            break

    log = {k: np.asarray(v) for k, v in log.items()}
    log["events"] = dist.impulse_times
    log["completed"] = completed
    if record_traj:
        log["traj"] = np.asarray(traj)
        log["path"] = path.xy
    return log


# --------------------------------------------------------------------------
try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:                                     # pragma: no cover
    gym = None


if gym is not None:

    class PathFollowEnv(gym.Env):
        """Gymnasium env. mode='gains' trains the hybrid; mode='direct' trains TD3."""

        metadata = {"render_modes": []}

        def __init__(self, cfg: SimConfig | None = None, mode: str = "gains",
                     train_conditions=("clean",), domain_randomise: bool = False,
                     base_controller: PathFollowController | None = None,
                     w_effort: float = 0.02, w_he: float = 0.1):
            super().__init__()
            self.cfg = cfg or SimConfig()
            self.mode = mode
            self.train_conditions = list(train_conditions)
            self.dr = domain_randomise
            self.base = base_controller
            self.w_effort, self.w_he = w_effort, w_he
            adim = 6 if mode == "gains" else 2
            self.action_space = spaces.Box(-1, 1, (adim,), np.float32)
            self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)

        # -- helpers ---------------------------------------------------
        def _sample_noise(self) -> NoiseConfig:
            name = self.rng.choice(self.train_conditions)
            cfg = CONDITIONS[name]
            if not self.dr:
                return cfg
            import copy
            c = copy.deepcopy(cfg)
            c.slip_delta = float(self.rng.uniform(0, 0.35))
            c.sensor_delay_s = float(self.rng.choice([0.0, 0.05, 0.10, 0.15, 0.25]))
            c.impulse_rate_hz = float(self.rng.uniform(0, 2.0))
            return c

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.rng = np.random.default_rng(seed)
            self.path = PATHS[self.cfg.path]()
            self.robot = DiffDriveRobot(self.cfg.robot)
            self.dt = self.cfg.robot.dt
            self.noise = self._sample_noise()
            self.dist = Disturber(self.noise, self.dt, self.cfg.lane_half_width, self.rng)
            self.robot.reset(self.path.xy[0, 0],
                             self.path.xy[0, 1] + self.rng.normal(0, 0.02),
                             self.path.theta[0] + self.rng.normal(0, 0.05))
            if self.base is not None:
                self.base.reset()
            self.k, self.hint = 0, 0
            self.cte_prev = self.he_prev = 0.0
            self.hist = np.zeros(2)
            self.prev_omega = 0.0
            return self._observe()[0], {}

        def _observe(self):
            t = self.k * self.dt
            z = self.dist.measure(self.robot.state, t)
            self.hint, cte = self.path.project(z[0], z[1], self.hint)
            kappa = float(self.path.kappa[self.hint])
            ld = max(1, int(self.cfg.v_nom * self.cfg.lookahead_s / 0.002))
            th_ref = self.path.lookahead_heading(self.hint, ld)
            he = float(np.arctan2(np.sin(th_ref - z[2]), np.cos(th_ref - z[2])))
            obs = build_obs(cte, he, kappa, 0.5 * (self.robot.vL + self.robot.vR),
                            (self.robot.vR - self.robot.vL) / self.cfg.robot.wheelbase,
                            self.cte_prev, self.he_prev, self.dt,
                            self.noise.sensor_delay_s, self.hist)
            return obs, cte, he, kappa

        def step(self, action):
            obs, cte, he, kappa = self._observe()
            if self.mode == "gains":
                self.base.policy = lambda _o, a=action: a
                v, omega = self.base(cte, he, kappa, obs)
            else:
                a = np.clip(action, -1, 1)
                v = self.cfg.v_nom * (0.5 + 0.25 * (a[0] + 1))
                omega = float(a[1] * 2.8)
            vL, vR = DiffDriveRobot.to_wheels(v, omega, self.cfg.robot.wheelbase)
            cmd = self.dist.actuate(np.array([vL, vR]))
            self.robot.step(cmd[0], cmd[1], self.dist.slip())

            # reward: tracking + heading + control-effort penalty (declare it!)
            r = -(cte / self.cfg.lane_half_width) ** 2 \
                - self.w_he * he ** 2 \
                - self.w_effort * ((omega - self.prev_omega) / self.dt / 28.0) ** 2
            self.prev_omega = omega
            self.hist[1], self.hist[0] = self.hist[0], omega
            self.cte_prev, self.he_prev = cte, he
            self.k += 1

            _, true_cte = self.path.project(self.robot.x, self.robot.y, self.hint)
            terminated = abs(true_cte) > self.cfg.diverge_thresh * 2.5
            if terminated:
                r -= 50.0
            truncated = (self.k * self.dt >= self.cfg.horizon_s) or \
                        (self.path.s[self.hint] > self.path.length - 0.05)
            nxt, *_ = self._observe()
            return nxt, float(r), bool(terminated), bool(truncated), {}
