"""Statistics and figures.

Five seeds and a bare mean, which is what the draft reports, cannot distinguish
a 22% improvement from seed luck. This module produces what a reviewer expects:

  * mean with a BCa-free percentile bootstrap 95% CI (10k resamples)
  * paired comparison across shared seeds (same disturbance stream per seed —
    that pairing is why the seeds must be shared across arms)
  * Wilcoxon signed-rank (no normality assumption) + Holm-Bonferroni correction
    across the family of comparisons in each condition
  * Cliff's delta as a non-parametric effect size, reported next to every p
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(x, n=10000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = sum((ai > b).sum() for ai in a)
    lt = sum((ai < b).sum() for ai in a)
    return (gt - lt) / (len(a) * len(b))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def summarise(df, metric="mcte", by=("path", "condition", "arm")):
    rows = []
    for key, g in df.groupby(list(by)):
        lo, hi = bootstrap_ci(g[metric])
        rows.append(dict(zip(by, key), n=len(g), mean=g[metric].mean(),
                         median=g[metric].median(), sd=g[metric].std(),
                         ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def pairwise(df, metric="mcte", reference="pid_nominal"):
    out = []
    for (path, cond), g in df.groupby(["path", "condition"]):
        arms = sorted(g["arm"].unique())
        piv = g.pivot_table(index="seed", columns="arm", values=metric)
        pv, recs = [], []
        for a, b in itertools.combinations(arms, 2):
            common = piv[[a, b]].dropna()
            if len(common) < 5:
                continue
            if np.allclose(common[a].values, common[b].values):
                continue          # identical arms (e.g. oracle == nominal on clean)
            try:
                _, p = stats.wilcoxon(common[a], common[b])
            except ValueError:
                p = 1.0
            if not np.isfinite(p):
                continue
            d = cliffs_delta(common[a], common[b])
            recs.append(dict(path=path, condition=cond, arm_a=a, arm_b=b,
                             mean_a=common[a].mean(), mean_b=common[b].mean(),
                             pct_change=100 * (common[b].mean() - common[a].mean())
                             / max(abs(common[a].mean()), 1e-12),
                             cliffs_delta=d, p_raw=p, n=len(common)))
            pv.append(p)
        if recs:
            for r, pa in zip(recs, holm(pv)):
                r["p_holm"] = pa
            out += recs
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figures
def figures(df, outdir="figures", metric="mcte"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import os
    os.makedirs(outdir, exist_ok=True)
    conds = list(df["condition"].unique())
    arms = sorted(df["arm"].unique())
    fig, axes = plt.subplots(1, len(conds), figsize=(3.2 * len(conds), 3.6),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, conds):
        sub = df[df.condition == c]
        data = [sub[sub.arm == a][metric].dropna().values for a in arms]
        try:
            ax.boxplot(data, tick_labels=arms, showfliers=False)
        except TypeError:                       # matplotlib < 3.9
            ax.boxplot(data, labels=arms, showfliers=False)
        ax.scatter(np.concatenate([np.full(len(d), i + 1) + np.random.uniform(-.08, .08, len(d))
                                   for i, d in enumerate(data)]),
                   np.concatenate(data), s=6, alpha=.4, color="k")
        ax.set_title(c)
        ax.tick_params(axis="x", rotation=90, labelsize=7)
    axes[0].set_ylabel(metric)
    fig.tight_layout()
    fig.savefig(f"{outdir}/{metric}_by_condition.png", dpi=200)
    print(f"wrote {outdir}/{metric}_by_condition.png")


def main(csv="results/raw_episodes.csv", metric="mcte"):
    df = pd.read_csv(csv)
    s = summarise(df, metric)
    s.to_csv(f"results/summary_{metric}.csv", index=False)
    p = pairwise(df, metric)
    p.to_csv(f"results/pairwise_{metric}.csv", index=False)
    print(s.to_string(index=False))
    if len(p):
        print("\nSignificant after Holm (p<0.05):")
        print(p[p.p_holm < 0.05].to_string(index=False))
    figures(df, metric=metric)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/raw_episodes.csv")
    ap.add_argument("--metric", default="mcte")
    a = ap.parse_args()
    main(a.csv, a.metric)
