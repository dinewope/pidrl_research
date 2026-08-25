"""Performance metrics.

Fixes three defects in the draft's metric set:

1. "Settling time = time to return to 95% of pre-disturbance value" is undefined
   for a path-follower with no step input. Replaced by *event-locked recovery
   time*: for each injected impulse, the time until |CTE| re-enters the
   pre-event band and stays there for 0.5 s. Runs with no event report NaN, not 0.
2. "Oscillation frequency = zero crossings per second" over-counts by 2x: one
   full cycle has two crossings. Corrected, and reported alongside a spectral
   estimate (dominant frequency of the CTE PSD) as a cross-check.
3. No control-effort metric at all, so a policy that chatters the wheels at 50 Hz
   scores as "good". Total variation of omega and the saturation duty cycle make
   that visible.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def _bandpower_peak(e: np.ndarray, dt: float) -> float:
    if len(e) < 64:
        return float("nan")
    f, p = signal.welch(e - e.mean(), fs=1 / dt, nperseg=min(1024, len(e)))
    return float(f[int(np.argmax(p))])


def recovery_times(t, cte, event_times, dt, hold=0.5, tol=1.5):
    """Time from each impulse until |CTE| returns to tol * pre-event level."""
    out = []
    hold_n = int(hold / dt)
    for te in event_times:
        i0 = int(te / dt)
        pre = np.abs(cte[max(0, i0 - int(0.5 / dt)):i0])
        band = tol * (pre.mean() if len(pre) else np.abs(cte).mean()) + 1e-3
        j = i0
        while j < len(cte) - hold_n:
            if np.all(np.abs(cte[j:j + hold_n]) <= band):
                out.append(t[j] - te)
                break
            j += 1
        else:
            out.append(float("nan"))
    return out


def evaluate(log: dict, dt: float, diverge_thresh: float = 1.0) -> dict:
    cte = np.asarray(log.get("cte_true", log["cte"]))   # ground truth
    he = np.asarray(log["he"])
    om = np.asarray(log["omega"])
    t = np.asarray(log["t"])
    sat = np.asarray(log["saturated"], float)
    abs_e = np.abs(cte)

    crossings = int(np.sum(np.diff(np.sign(cte)) != 0))
    T = max(t[-1] - t[0], 1e-9)

    m = {
        "mcte": float(abs_e.mean()),                       # = IAE / T
        "rmse_cte": float(np.sqrt((cte**2).mean())),
        "max_cte": float(abs_e.max()),
        "p95_cte": float(np.percentile(abs_e, 95)),
        "iae": float(abs_e.sum() * dt),
        "itae": float((t * abs_e).sum() * dt),
        "ise": float((cte**2).sum() * dt),
        "mean_abs_he": float(np.abs(he).mean()),
        "osc_freq_hz": crossings / (2.0 * T),              # /2: two crossings per cycle
        "psd_peak_hz": _bandpower_peak(cte, dt),
        "tv_omega": float(np.abs(np.diff(om)).sum()),      # control smoothness
        "rms_domega": float(np.sqrt((np.diff(om) ** 2).mean()) / dt),
        "sat_duty": float(sat.mean()),
        "diverged": bool(abs_e.max() > diverge_thresh),
        "completed": bool(log.get("completed", True)),
    }
    rt = recovery_times(t, cte, log.get("events", []), dt)
    m["recovery_time_mean"] = float(np.nanmean(rt)) if len(rt) else float("nan")
    m["n_events"] = len(rt)
    m["recovery_fail_rate"] = float(np.mean(np.isnan(rt))) if len(rt) else float("nan")
    return m
