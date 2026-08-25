# pidrl-bench — a single-environment benchmark for PID / TD3 / RL-tuned PID

Everything runs on free tools: Python, NumPy, SciPy, Gymnasium, Stable-Baselines3,
PyTorch CPU. No MATLAB, no Simulink, no paid licence. Full grid finishes in a few
hours on a laptop; TD3 training is the only slow part and fits inside a free
Google Colab session.

## Install

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
# 1. Tune every classical baseline with a declared objective and a fixed budget.
python -m pidrl.tune_pid --trials 400 --out results/pid_gains.json

# 2. Train the RL arms. Matched budget, five training seeds each.
for s in 0 1 2 3 4; do
  python -m pidrl.train_rl --mode direct --seed $s               # TD3 end-to-end, clean
  python -m pidrl.train_rl --mode direct --dr --seed $s          # TD3 end-to-end, randomised
  python -m pidrl.train_rl --mode gains  --seed $s               # RL-tuned PID, clean
  python -m pidrl.train_rl --mode gains  --dr --seed $s          # RL-tuned PID, randomised
done

# 3. Evaluate everything on the same seeds, conditions and paths.
python -m pidrl.run_experiments --n-seeds 30

# 4. Analytical delay margin + its empirical verification (the headline result).
python -m pidrl.theory

# 5. Statistics + figures.
python -m pidrl.analysis --metric mcte
python -m pidrl.analysis --metric tv_omega
python -m pidrl.analysis --metric max_cte
```

Smoke test before committing to the full run (about a minute):

```bash
python -m pidrl.tune_pid --trials 30
python -m pidrl.run_experiments --paths sinusoid --conditions clean slip_severe \
       latency_250 combined --n-seeds 12 --horizon 40
python -m pidrl.analysis
```

## What each module guarantees

| module | guarantee it protects |
|---|---|
| `env.rollout` | one simulator, one integrator, one noise stream for every arm |
| `metrics.evaluate` | metrics computed on **ground-truth** CTE, never on the noisy measurement |
| `tune_pid` | classical baselines get the same search budget the RL arms get |
| `run_experiments` | shared evaluation seeds across arms, so comparisons can be paired |
| `theory` | closed-form delay margin, then the sweep that tests the prediction |
| `analysis` | bootstrap CIs, Wilcoxon + Holm, Cliff's delta — not bare means of 5 runs |

## Reproducibility checklist

* every episode is written to `results/raw_episodes.csv`; nothing is aggregated early
* `results/raw_episodes_provenance.json` records git SHA, versions, host, timestamp
* tuning seeds (101–103) are disjoint from evaluation seeds (1000–1029)
* `pidrl/tune_pid.py` prints the objective; quote it verbatim in the paper
