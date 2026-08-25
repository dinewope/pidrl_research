"""Differential-drive kinematics with first-order wheel dynamics and hard limits.

Pure kinematics (the model in the draft) is optimistic: it lets a controller
command an infinite wheel acceleration, which is exactly what makes a chattering
RL policy look competitive. A first-order lag + rate limit + saturation is one
line of physics and removes that free lunch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RobotParams:
    wheelbase: float = 0.160         # TurtleBot3 Burger track width [m]
    wheel_radius: float = 0.033      # [m]
    v_wheel_max: float = 0.26        # max wheel linear speed [m/s]
    a_wheel_max: float = 2.0         # max wheel linear accel [m/s^2]
    tau_motor: float = 0.05          # first-order motor lag [s]
    dt: float = 0.01                 # 100 Hz


class DiffDriveRobot:
    def __init__(self, p: RobotParams | None = None):
        self.p = p or RobotParams()
        self.reset()

    def reset(self, x=0.0, y=0.0, theta=0.0):
        self.x, self.y, self.theta = float(x), float(y), float(theta)
        self.vL = self.vR = 0.0
        return self.state

    @property
    def state(self):
        return np.array([self.x, self.y, self.theta, self.vL, self.vR])

    def step(self, vL_cmd: float, vR_cmd: float, slip: tuple[float, float] = (0.0, 0.0)):
        p = self.p
        dt = p.dt
        vL_cmd = float(np.clip(vL_cmd, -p.v_wheel_max, p.v_wheel_max))
        vR_cmd = float(np.clip(vR_cmd, -p.v_wheel_max, p.v_wheel_max))

        # first-order motor response toward command, then rate limit
        alpha = dt / (p.tau_motor + dt)
        for attr, cmd in (("vL", vL_cmd), ("vR", vR_cmd)):
            v_old = getattr(self, attr)
            v_new = v_old + alpha * (cmd - v_old)
            dv_max = p.a_wheel_max * dt
            v_new = v_old + np.clip(v_new - v_old, -dv_max, dv_max)
            setattr(self, attr, float(np.clip(v_new, -p.v_wheel_max, p.v_wheel_max)))

        # slip acts on realised wheel speed: v_actual = v * (1 + delta)
        vL = self.vL * (1.0 + slip[0])
        vR = self.vR * (1.0 + slip[1])

        v = 0.5 * (vL + vR)
        omega = (vR - vL) / p.wheelbase

        # RK2 (midpoint) integration of the unicycle
        th_mid = self.theta + 0.5 * omega * dt
        self.x += v * np.cos(th_mid) * dt
        self.y += v * np.sin(th_mid) * dt
        self.theta = float(np.arctan2(np.sin(self.theta + omega * dt),
                                      np.cos(self.theta + omega * dt)))
        return self.state

    @staticmethod
    def to_wheels(v: float, omega: float, wheelbase: float):
        return v - omega * wheelbase / 2.0, v + omega * wheelbase / 2.0
