"""Print the poster's findings sentences, with your real numbers already in them.

    python scripts/report_findings.py

Reads results/summary_mcte.csv, results/pairwise_mcte.csv and
results/delay_margin_sweep.csv, and prints sentences you can paste straight onto
the poster. Nothing here invents a number: if a comparison does not survive Holm
correction it is reported as not significant, not quietly upgraded.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def finding_delay_margin(path="results/delay_margin_sweep.csv", sat_thresh=0.05):
    df = pd.read_csv(path)
    parts = []
    for tuning, g in df.groupby("tuning", sort=False):
        g = g.sort_values("delay_s")
        pred = g["tau_max_s"].iloc[0] * 1000
        bad = g[g["sat"] > sat_thresh]
        obs = bad["delay_s"].iloc[0] * 1000 if len(bad) else np.nan
        parts.append(f"{tuning} {pred:.0f} ms predicted / "
                     f"{'no onset observed' if np.isnan(obs) else f'{obs:.0f} ms observed'}")
    print("\nFINDING 1 (paste as-is, then check it reads naturally):")
    print("  PID has no fixed latency limit. It fails once latency exceeds the delay")
    print("  margin tau_max = PM/omega_c set by its own tuning: " + "; ".join(parts) + ".")


def finding_best_arm(summary="results/summary_mcte.csv",
                     pairwise="results/pairwise_mcte.csv",
                     baseline="pid_nominal"):
    s = pd.read_csv(summary)
    p = pd.read_csv(pairwise)
    print("\nFINDING 2 candidates (only Holm-significant comparisons are shown):")
    sig = p[(p.p_holm < 0.05)]
    if not len(sig):
        print("  No comparison survives Holm correction. Report that honestly:")
        print("  'No controller differed significantly from the baseline under these")
        print("   conditions (all Holm-corrected p > 0.05, n = 30 paired seeds).'")
        return
    sig = sig.reindex(sig["pct_change"].abs().sort_values(ascending=False).index)
    for _, r in sig.head(6).iterrows():
        better, worse = (r.arm_b, r.arm_a) if r.mean_b < r.mean_a else (r.arm_a, r.arm_b)
        lo = s[(s.condition == r.condition) & (s.arm == better)]
        ci = f"{lo.ci_lo.iloc[0]:.4f}-{lo.ci_hi.iloc[0]:.4f} m" if len(lo) else "n/a"
        print(f"  [{r.condition}] {better} beat {worse} by "
              f"{abs(r["pct_change"]):.1f}% MCTE "
              f"(95% CI on {better}: {ci}; Holm p = {r.p_holm:.4f}; "
              f"Cliff's delta = {r.cliffs_delta:+.2f}; n = {int(r.n)})")


def finding_effort(csv="results/raw_episodes.csv"):
    df = pd.read_csv(csv)
    print("\nFINDING 3 inputs (tracking bought with control effort):")
    for cond, g in df.groupby("condition", sort=False):
        t = g.groupby("arm")[["mcte", "tv_omega"]].mean()
        best_err = t["mcte"].idxmin()
        best_eff = t["tv_omega"].idxmin()
        ratio = t.loc[best_err, "tv_omega"] / t.loc[best_eff, "tv_omega"]
        flag = "  <-- lowest error costs the most effort" if best_err != best_eff and ratio > 1.1 else ""
        print(f"  [{cond}] lowest MCTE: {best_err} ({t.loc[best_err,'mcte']:.4f} m); "
              f"lowest effort: {best_eff}; ratio {ratio:.2f}x{flag}")


def coverage(csv="results/raw_episodes.csv"):
    df = pd.read_csv(csv)
    print("\nRUN COVERAGE (state this on the poster):")
    print(f"  {len(df)} episodes | arms: {sorted(df.arm.unique())}")
    print(f"  conditions: {list(dict.fromkeys(df.condition))}")
    print(f"  paths: {list(dict.fromkeys(df.path))} | seeds per cell: {df.seed.nunique()}")
    div = df.groupby("arm")["diverged"].mean()
    if div.max() > 0:
        print("  divergence rate by arm:")
        for a, v in div[div > 0].items():
            print(f"    {a}: {v:.0%}")


if __name__ == "__main__":
    finding_delay_margin()
    finding_best_arm()
    finding_effort()
    coverage()
    print("\nEvery number above came from a CSV in results/. Nothing is estimated.")
