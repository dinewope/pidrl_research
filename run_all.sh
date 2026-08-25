#!/usr/bin/env bash
set -euo pipefail
python -m pidrl.tune_pid --trials "${TRIALS:-400}"
for s in 0 1 2 3 4; do
  python -m pidrl.train_rl --mode direct --seed "$s"
  python -m pidrl.train_rl --mode direct --dr --seed "$s"
  python -m pidrl.train_rl --mode gains  --seed "$s"
  python -m pidrl.train_rl --mode gains  --dr --seed "$s"
done
python -m pidrl.run_experiments --n-seeds "${SEEDS:-30}"
for m in mcte max_cte tv_omega osc_freq_hz recovery_time_mean; do
  python -m pidrl.analysis --metric "$m"
done
