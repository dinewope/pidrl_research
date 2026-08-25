from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def effective_gains(kp_lat, kd_lat, kp_head, v):
    return kp_lat, kd_lat + kp_head / v


def crossover(kp, kd_eff, v):
    def mag(w):
        return v * np.hypot(kp, w * kd_eff) / w**2 - 1.0
    lo, hi = 1e-4, 1e4
    if mag(lo) * mag(hi) > 0:
        return float("nan")
    return brentq(mag, lo, hi, xtol=1e-10)


def delay_margin(kp_lat, kd_lat, kp_head, v):
    """Return (w_c [rad/s], phase margin [deg], delay margin [s])."""
    kp, kd_eff = effective_gains(kp_lat, kd_lat, kp_head, v)
    wc = crossover(kp, kd_eff, v)
    if not np.isfinite(wc):
        return float("nan"), float("nan"), float("nan")
    pm = np.arctan2(wc * kd_eff, kp)
    return wc, np.degrees(pm), pm / wc


def verify(gain_sets=None, delays=None, seeds=(1, 2, 3), horizon=40.0):
    """Sweep latency for several tunings; compare the empirical break point to tau_max."""
    from .controllers import PIDGains, PathFollowController
    from .env import SimConfig, rollout
    from .metrics import evaluate
    from .noise import NoiseConfig

    cfg = SimConfig(horizon_s=horizon)
    gain_sets = gain_sets or [
        ("gentle", 2.0, 0.05, 2.0),
        ("medium", 8.0, 0.60, 4.0),
        ("aggressive", 25.0, 2.00, 8.0),
    ]
    delays = delays or [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.0]
    rows = []
    for name, kp, kd, kph in gain_sets:
        wc, pm, tmax = delay_margin(kp, kd, kph, cfg.v_nom)
        print(f"\n{name:10s} kp={kp} kd={kd} kph={kph} -> "
              f"w_c={wc:.2f} rad/s  PM={pm:.1f} deg  tau_max={tmax*1000:.0f} ms")
        for d in delays:
            nc = NoiseConfig(f"lat_{int(d*1000)}", sensor_delay_s=d)
            ms = [evaluate(rollout(PathFollowController(
                PIDGains(kp, 0.02, kd), PIDGains(kph, 0, 0.02), cfg.robot.dt,
                v_nom=cfg.v_nom), cfg, nc, s), cfg.robot.dt) for s in seeds]
            rows.append(dict(tuning=name, tau_max_s=tmax, delay_s=d,
                             mcte=np.mean([m["mcte"] for m in ms]),
                             max_cte=np.mean([m["max_cte"] for m in ms]),
                             osc=np.mean([m["osc_freq_hz"] for m in ms]),
                             sat=np.mean([m["sat_duty"] for m in ms]),
                             div=np.mean([m["diverged"] for m in ms])))
            r = rows[-1]
            flag = "  <-- past predicted margin" if d > tmax else ""
            print(f"   tau={d*1000:5.0f} ms  mcte={r['mcte']:.4f}  "
                  f"max={r['max_cte']:.3f}  osc={r['osc']:.2f} Hz  "
                  f"sat={r['sat']:.2f}  div={r['div']:.1f}{flag}")
    import pandas as pd
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import os
    df = verify()
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/delay_margin_sweep.csv", index=False)
    print("\nwrote results/delay_margin_sweep.csv")
