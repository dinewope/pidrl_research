"""Full factorial runner: arms x conditions x paths x seeds -> one tidy CSV.

Every row is one episode. Never aggregate before writing the CSV: aggregation is
a reversible analysis choice, and reviewers (and you, in three weeks) will want
the raw distribution.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np
import pandas as pd

from .controllers import (DirectRLController, HybridRLPID, PIDGains,
                          PathFollowController, SmithPredictorController)
from .env import SimConfig, rollout
from .metrics import evaluate
from .noise import CONDITIONS

EVAL_SEEDS = list(range(1000, 1030))          # 30 evaluation seeds, disjoint from tuning
EVAL_PATHS = ["sinusoid", "figure_eight", "square_corners", "lane_change"]


def build_arms(gains_table, models_dir="models", rl_seed=0):
    """Return {arm_name: factory(cfg, condition_name) -> controller}."""
    cfg = SimConfig()
    dt = cfg.robot.dt
    nom = gains_table["nominal"]["gains"]

    def _pid(g):
        return (PIDGains(g[0], g[1], g[2]), PIDGains(g[3], 0.0, g[4]))

    arms = {}
    arms["pid_nominal"] = lambda c: PathFollowController(
        *_pid(nom), dt, v_nom=cfg.v_nom)
    arms["pid_oracle"] = lambda c: PathFollowController(
        *_pid(gains_table.get(c, gains_table["nominal"])["gains"]), dt, v_nom=cfg.v_nom)
    arms["pid_smith"] = lambda c: SmithPredictorController(
        *_pid(nom), dt, delay_s=CONDITIONS[c].sensor_delay_s or 0.01, v_nom=cfg.v_nom)

    # --- RL arms, only if the checkpoints exist -------------------------
    from pathlib import Path
    try:
        from .train_rl import load_policy
    except Exception:
        load_policy = None
    if load_policy is not None:
        for tag, mode in (("td3_direct_clean", "direct"), ("td3_direct_dr", "direct"),
                          ("td3_gains_clean", "gains"), ("td3_gains_dr", "gains")):
            p = Path(models_dir) / f"{tag}_s{rl_seed}.zip"
            if not p.exists():
                continue
            pol = load_policy(str(p))
            if mode == "direct":
                arms[tag] = (lambda c, pol=pol: DirectRLController(pol, dt, cfg.v_nom))
            else:
                arms[tag] = (lambda c, pol=pol: HybridRLPID(*_pid(nom), dt, policy=pol,
                                                            v_nom=cfg.v_nom))
                # ablation: same architecture, gains frozen at their mean multiplier.
                # Isolates "adaptation helps" from "the PID backbone helps".
                arms[tag + "_frozen"] = (lambda c: HybridRLPID(*_pid(nom), dt,
                                                               policy=None, v_nom=cfg.v_nom))
    return arms


def provenance():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        sha = "unversioned"
    return {"git_sha": sha, "python": platform.python_version(),
            "numpy": np.__version__, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "host": platform.platform()}


def main(gains_path="results/pid_gains.json", out="results/raw_episodes.csv",
         paths=None, conditions=None, seeds=None, horizon=60.0):
    gains_table = json.load(open(gains_path))
    arms = build_arms(gains_table)
    paths = paths or EVAL_PATHS
    conditions = conditions or list(CONDITIONS)
    seeds = seeds or EVAL_SEEDS

    rows = []
    for path in paths:
        cfg = SimConfig(path=path, horizon_s=horizon)
        for cond in conditions:
            for arm, factory in arms.items():
                t0 = time.perf_counter()
                for sd in seeds:
                    log = rollout(factory(cond), cfg, CONDITIONS[cond], sd)
                    m = evaluate(log, cfg.robot.dt)
                    m.update(arm=arm, condition=cond, path=path, seed=sd)
                    rows.append(m)
                dtms = (time.perf_counter() - t0) / len(seeds) * 1e3
                print(f"{path:15s} {cond:13s} {arm:20s} "
                      f"mcte={np.mean([r['mcte'] for r in rows[-len(seeds):]]):.4f} "
                      f"({dtms:.0f} ms/ep)")
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    with open(out.replace(".csv", "_provenance.json"), "w") as f:
        json.dump(provenance(), f, indent=2)
    print(f"\nwrote {out}  ({len(df)} episodes)")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gains", default="results/pid_gains.json")
    ap.add_argument("--out", default="results/raw_episodes.csv")
    ap.add_argument("--horizon", type=float, default=60.0)
    ap.add_argument("--paths", nargs="*")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--n-seeds", type=int, default=30)
    a = ap.parse_args()
    main(a.gains, a.out, a.paths, a.conditions,
         list(range(1000, 1000 + a.n_seeds)), a.horizon)
