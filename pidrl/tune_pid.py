"""Automatic PID tuning with an explicitly declared objective.

Two tuned baselines are produced, and you must report both:

  pid_nominal  -- tuned once on the clean plant, then frozen. This is the
                  "fixed-gain PID" of the draft and the honest description of
                  what most deployments actually ship.
  pid_oracle   -- retuned separately for every noise condition, with the same
                  search budget the RL agents get. This is the ceiling of what
                  classical control can do if you knew the disturbance in
                  advance. If the hybrid cannot beat pid_oracle, say so; that
                  is a finding, not a failure.

Objective (declare it in the paper, verbatim):

    J = MCTE / (0.05 * lane_half_width)          tracking, in units of 1 cm
      + W_U * (TV(omega) / T) / omega_max        control effort, normalised
      + W_S * saturation_duty
      + 1e3 * diverged

Every term is normalised so that none silently dominates. That normalisation is
not cosmetic: with raw ITAE/T^2 against 0.02*TV/T, the effort term was ~200x the
tracking term at these error scales, so the search minimised actuator motion and
ignored tracking entirely -- producing an "oracle" that tracked *worse* than the
nominal tuning in every condition. Tracking now leads by roughly 3:1 at typical
values, which is what you want from a baseline meant to represent the best a
classical controller can do.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict

import numpy as np

from .controllers import PIDGains, PathFollowController
from .env import SimConfig, rollout
from .metrics import evaluate
from .noise import CONDITIONS, NoiseConfig

W_U, W_S = 0.05, 1.0
OMEGA_MAX = 2.8


def cost(ms: list[dict], T: float, lane_half_width: float = 0.20) -> float:
    if any(m["diverged"] for m in ms):
        return 1e3 + np.mean([m["mcte"] for m in ms])
    return float(np.mean([m["mcte"] / (0.05 * lane_half_width)
                          + W_U * (m["tv_omega"] / T) / OMEGA_MAX
                          + W_S * m["sat_duty"] for m in ms]))


def evaluate_gains(g, cfg: SimConfig, noise: NoiseConfig, seeds) -> float:
    kp, ki, kd, kph, kdh = g
    ms = []
    for sd in seeds:
        c = PathFollowController(PIDGains(kp, ki, kd), PIDGains(kph, 0.0, kdh),
                                 cfg.robot.dt, v_nom=cfg.v_nom)
        ms.append(evaluate(rollout(c, cfg, noise, sd), cfg.robot.dt))
    return cost(ms, cfg.horizon_s, cfg.lane_half_width)


def tune(cfg: SimConfig, noise: NoiseConfig, n_trials: int = 200,
         seeds=(101, 102, 103), seed: int = 0, verbose: bool = True,
         warm_start=None):
    """Random search in log-space. Deterministic given `seed`; report n_trials.

    `warm_start` seeds the search with an existing gain vector (in practice the
    nominal tuning). Without it, a sparse random search over five log-scaled
    dimensions can easily return a per-condition 'oracle' that is *worse* than
    the fixed-gain baseline, which makes the fairness arm meaningless. With it,
    the oracle is guaranteed to be at least as good as nominal by construction.
    """
    rng = np.random.default_rng(seed)
    best, best_g = np.inf, None
    if warm_start is not None:
        best_g = tuple(warm_start)
        best = evaluate_gains(best_g, cfg, noise, seeds)
        if verbose:
            print(f"  [ws ] J={best:.4f}  (warm start from nominal)")
    for i in range(n_trials):
        g = (10 ** rng.uniform(-0.3, 1.6),      # kp lateral
             10 ** rng.uniform(-2.5, -0.3),     # ki lateral
             10 ** rng.uniform(-2.0, 0.6),      # kd lateral
             10 ** rng.uniform(-0.3, 1.2),      # kp heading
             10 ** rng.uniform(-2.5, -0.3))     # kd heading
        J = evaluate_gains(g, cfg, noise, seeds)
        if J < best:
            best, best_g = J, g
            if verbose:
                print(f"  [{i:3d}] J={J:.4f}  kp={g[0]:.2f} ki={g[1]:.3f} "
                      f"kd={g[2]:.3f} kph={g[3]:.2f} kdh={g[4]:.3f}")
    return {"gains": list(best_g), "cost": best, "n_trials": n_trials,
            "condition": noise.name}


def main(out="results/pid_gains.json", n_trials=200):
    cfg = SimConfig()
    table = {}
    print("== nominal tuning (clean) ==")
    table["nominal"] = tune(cfg, CONDITIONS["clean"], n_trials, seed=0)
    for i, (name, nc) in enumerate(CONDITIONS.items(), start=1):
        if name == "clean":
            continue
        print(f"== oracle tuning ({name}) ==")
        # distinct search seed per condition, otherwise every condition explores
        # the identical candidate sequence and the 'oracle' collapses onto the
        # nominal tuning for purely numerical reasons
        table[name] = tune(cfg, nc, n_trials, seed=i,
                           warm_start=table["nominal"]["gains"])
    import os
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(table, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--out", default="results/pid_gains.json")
    a = ap.parse_args()
    main(a.out, a.trials)
