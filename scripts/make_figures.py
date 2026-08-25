"""Generate the four poster/paper figures from results/.

    python scripts/make_figures.py

Reads results/delay_margin_sweep.csv and results/raw_episodes.csv, writes
figures/F1..F4 at 300 dpi. Poster-sized fonts: everything must be legible from
two metres, which means nothing below 11 pt at the sizes used here.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FIG = "figures"
INK = "#1b1b1b"
ACCENT = ["#0b6e8a", "#c2571a", "#5a3f8f", "#2e7d32", "#8a1c3b"]

plt.rcParams.update({
    "font.size": 13, "axes.labelsize": 14, "axes.titlesize": 15,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white",
    "savefig.facecolor": "white", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.6,
})


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    path = f"{FIG}/{name}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("wrote", path)
    return path


# --------------------------------------------------------------- F1
def fig1_delay_margin(csv="results/delay_margin_sweep.csv"):
    """The headline: predicted tau_max vs where instability actually appears."""
    df = pd.read_csv(csv)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    onsets = {}
    for i, (tuning, g) in enumerate(df.groupby("tuning", sort=False)):
        g = g.sort_values("delay_s")
        tmax = g["tau_max_s"].iloc[0]
        ax.plot(g["delay_s"] * 1000, g["sat"], "o-", color=ACCENT[i],
                label=f"{tuning}", lw=2, ms=6)
        ax.axvline(tmax * 1000, color=ACCENT[i], ls="--", lw=1.8, alpha=.85)
        ax.annotate(rf"$\tau_{{max}}$={tmax*1000:.0f} ms", (tmax * 1000, 0.92 - .12 * i),
                    color=ACCENT[i], fontsize=11, ha="right", rotation=90,
                    va="top", xytext=(-4, 0), textcoords="offset points")
        # observed onset: first delay whose saturation duty exceeds 5%
        bad = g[g["sat"] > 0.05]
        onsets[tuning] = (tmax, bad["delay_s"].iloc[0] if len(bad) else np.nan)

    ax.set_xlabel("sensor latency (ms)")
    ax.set_ylabel("actuator saturation duty")
    ax.set_title("Instability appears at the predicted margin")
    ax.legend(title="PID tuning", frameon=False)

    lim = max(max(v) for v in onsets.values()) * 1.25
    ax2.plot([0, lim], [0, lim], color="0.6", ls=":", lw=1.5, label="prediction = observation")
    for i, (tuning, (pred, obs)) in enumerate(onsets.items()):
        ax2.scatter(pred, obs, s=140, color=ACCENT[i], zorder=3, label=tuning)
        ax2.annotate(tuning, (pred, obs), xytext=(8, -14),
                     textcoords="offset points", fontsize=12, color=ACCENT[i])
    ax2.set_xlabel(r"predicted  $\tau_{max} = \mathrm{PM}/\omega_c$   (s)")
    ax2.set_ylabel("observed onset of saturation (s)")
    ax2.set_title("Closed form predicts the failure threshold")
    ax2.legend(frameon=False, loc="upper left")
    return _save(fig, "F1_delay_margin")


# --------------------------------------------------------------- F2
def fig2_mcte(csv="results/raw_episodes.csv", metric="mcte"):
    df = pd.read_csv(csv)
    conds = list(dict.fromkeys(df["condition"]))
    arms = sorted(df["arm"].unique())
    fig, axes = plt.subplots(1, len(conds), figsize=(2.9 * len(conds), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, c in zip(axes, conds):
        sub = df[df.condition == c]
        data = [sub[sub.arm == a][metric].dropna().values for a in arms]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, lw=2))
        for patch, col in zip(bp["boxes"], ACCENT):
            patch.set_facecolor(col)
            patch.set_alpha(0.30)
            patch.set_edgecolor(col)
        for i, d in enumerate(data):
            ax.scatter(np.full(len(d), i + 1) + rng.uniform(-.10, .10, len(d)), d,
                       s=10, alpha=.55, color=ACCENT[i % len(ACCENT)], zorder=3)
        ax.set_xticks(range(1, len(arms) + 1))
        ax.set_xticklabels(arms, rotation=35, ha="right", fontsize=11)
        ax.set_title(c)
    axes[0].set_ylabel("mean cross-track error (m)")
    fig.suptitle("Tracking error by disturbance condition — every seed shown", y=1.0)
    return _save(fig, "F2_mcte_by_condition")


# --------------------------------------------------------------- F3
def fig3_pareto(csv="results/raw_episodes.csv", only=None, name="F3_effort_vs_error",
                figsize=None):
    """Tracking error against control effort: the plot that answers 'but it tracks well'."""
    df = pd.read_csv(csv)
    conds = list(dict.fromkeys(df["condition"]))
    if only:
        conds = [c for c in conds if c in only]
        df = df[df.condition.isin(conds)]
    arms = sorted(df["arm"].unique())
    fig, axes = plt.subplots(1, len(conds), sharey=True,
                             figsize=figsize or (2.9 * len(conds), 4.2))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, conds):
        sub = df[df.condition == c]
        for i, a in enumerate(arms):
            s = sub[sub.arm == a]
            ax.scatter(s["mcte"], s["tv_omega"], s=26, alpha=.65,
                       color=ACCENT[i % len(ACCENT)], label=a if ax is axes[0] else None)
            ax.scatter(s["mcte"].mean(), s["tv_omega"].mean(), s=170, marker="X",
                       color=ACCENT[i % len(ACCENT)], edgecolor="white", lw=1.5, zorder=4)
        ax.set_xlabel("MCTE (m)")
        ax.set_title(c)
    axes[0].set_ylabel(r"control effort  TV($\omega$)")
    axes[0].legend(frameon=False, fontsize=11)
    if not only:      # the poster variant is too narrow for a suptitle
        fig.suptitle("Lower-left is better: tracking bought with actuator wear is not a win",
                     y=1.0)
    return _save(fig, name)


# --------------------------------------------------------------- F4
def fig4_trajectories(condition="combined", seed=1007):
    from pidrl.controllers import PIDGains, PathFollowController, SmithPredictorController
    from pidrl.env import SimConfig, rollout
    from pidrl.noise import CONDITIONS
    import json

    gains = json.load(open("results/pid_gains.json"))
    g = gains["nominal"]["gains"]
    cfg = SimConfig(path="sinusoid", horizon_s=60.0)
    dt = cfg.robot.dt
    lat, head = PIDGains(g[0], g[1], g[2]), PIDGains(g[3], 0.0, g[4])

    arms = {
        "PID (nominal)": PathFollowController(lat, head, dt, v_nom=cfg.v_nom),
        "PID + Smith": SmithPredictorController(lat, head, dt, delay_s=0.15, v_nom=cfg.v_nom),
    }
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ref = None
    for i, (name, ctrl) in enumerate(arms.items()):
        log = rollout(ctrl, cfg, CONDITIONS[condition], seed, record_traj=True)
        ref = log["path"]
        tr = log["traj"]
        ax.plot(tr[:, 0], tr[:, 1], color=ACCENT[i], lw=2.2, label=name, zorder=3)
    ax.plot(ref[:, 0], ref[:, 1], color="0.45", ls="--", lw=1.6, label="reference", zorder=2)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_title(f"Trajectories under '{condition}' (seed {seed})")
    return _save(fig, "F4_trajectories")


if __name__ == "__main__":
    fig1_delay_margin()
    fig2_mcte()
    fig3_pareto()
    # compact variant sized for the poster's narrow right column
    fig3_pareto(only=["clean", "combined"], name="F3_effort_vs_error_poster",
                figsize=(7.0, 3.4))
    fig4_trajectories()
