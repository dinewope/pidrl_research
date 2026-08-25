from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class NoiseConfig:
    name: str = "clean"
    impulse_rate_hz: float = 0.0        
    impulse_mag: tuple[float, float] = (0.5, 2.0)  
    impulse_len_steps: int = 1
    
    slip_delta: float = 0.0             
    slip_tau: float = 0.30             
   
    sensor_delay_s: float = 0.0
    actuator_delay_s: float = 0.0

    meas_sigma_xy: float = 0.005
    meas_sigma_theta: float = 0.01


class Disturber:
    def __init__(self, cfg: NoiseConfig, dt: float, lane_half_width: float,
                 rng: np.random.Generator):
        self.cfg, self.dt, self.w, self.rng = cfg, dt, lane_half_width, rng
        self.sensor_buf: deque = deque()
        self.act_buf: deque = deque()
        self.nd_sensor = int(round(cfg.sensor_delay_s / dt))
        self.nd_act = int(round(cfg.actuator_delay_s / dt))
        self._slip = np.zeros(2)
        self._impulse_left = 0
        self._impulse_vec = np.zeros(2)
        self.impulse_times: list[float] = []


    def measure(self, state: np.ndarray, t: float) -> np.ndarray:
        c = self.cfg
        z = state.copy()
        z[0] += self.rng.normal(0, c.meas_sigma_xy)
        z[1] += self.rng.normal(0, c.meas_sigma_xy)
        z[2] += self.rng.normal(0, c.meas_sigma_theta)

        if self._impulse_left > 0:
            z[:2] += self._impulse_vec
            self._impulse_left -= 1
        elif c.impulse_rate_hz > 0 and self.rng.random() < c.impulse_rate_hz * self.dt:
            mag = self.rng.uniform(*c.impulse_mag) * self.w
            ang = self.rng.uniform(0, 2 * np.pi)
            self._impulse_vec = mag * np.array([np.cos(ang), np.sin(ang)])
            self._impulse_left = c.impulse_len_steps
            self.impulse_times.append(t)
            z[:2] += self._impulse_vec
            self._impulse_left -= 1

        self.sensor_buf.append(z)
        while len(self.sensor_buf) > self.nd_sensor + 1:
            self.sensor_buf.popleft()
        return self.sensor_buf[0].copy()


    def actuate(self, cmd: np.ndarray) -> np.ndarray:
        self.act_buf.append(np.asarray(cmd, float))
        while len(self.act_buf) > self.nd_act + 1:
            self.act_buf.popleft()
        return self.act_buf[0].copy()

    def slip(self) -> tuple[float, float]:
        c = self.cfg
        if c.slip_delta <= 0:
            return (0.0, 0.0)
        if c.slip_tau <= 0:
            d = self.rng.uniform(-c.slip_delta, c.slip_delta, 2)
        else:
            a = np.exp(-self.dt / c.slip_tau)
            sigma = c.slip_delta / 2.0
            self._slip = a * self._slip + np.sqrt(1 - a**2) * self.rng.normal(0, sigma, 2)
            d = np.clip(self._slip, -c.slip_delta, c.slip_delta)
        return (float(d[0]), float(d[1]))



CONDITIONS: dict[str, NoiseConfig] = {
    "clean": NoiseConfig("clean"),
    "impulse_low": NoiseConfig("impulse_low", impulse_rate_hz=0.5),
    "impulse_high": NoiseConfig("impulse_high", impulse_rate_hz=2.0),
    "slip_mild": NoiseConfig("slip_mild", slip_delta=0.15),
    "slip_severe": NoiseConfig("slip_severe", slip_delta=0.35),
    "latency_100": NoiseConfig("latency_100", sensor_delay_s=0.10),
    "latency_250": NoiseConfig("latency_250", sensor_delay_s=0.25),
    "combined": NoiseConfig("combined", impulse_rate_hz=1.0, slip_delta=0.25,
                            sensor_delay_s=0.15),
}
