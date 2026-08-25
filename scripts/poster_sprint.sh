#!/usr/bin/env bash
# Poster sprint: real results, no RL agents, about 30 minutes of mostly unattended compute.
#
#   bash scripts/poster_sprint.sh /path/to/Sample_2.pptx
#
# Produces: results/*.csv, figures/F1-F4, poster_draft.pptx, and the findings
# sentences printed to the terminal. Everything is measured; nothing is invented.
#
# Scope: classical arms (pid_nominal, pid_oracle, pid_smith) plus the delay-margin
# theory. The RL arms are deliberately excluded — they need hours of training, and a
# poster that reports what you actually ran beats one that hand-waves at what you didn't.

set -euo pipefail
TEMPLATE="${1:?usage: poster_sprint.sh /path/to/Sample_2.pptx}"
TRIALS="${TRIALS:-150}"       # ~15 min. Use 400 if you have the time.
SEEDS="${SEEDS:-30}"
PATHS="${PATHS:-sinusoid}"    # add "figure_eight square_corners lane_change" if time allows

echo "=== 1/6  tuning classical baselines (~$((TRIALS/10)) min) ==="
python -m pidrl.tune_pid --trials "$TRIALS"

echo "=== 2/6  delay-margin theory + verification (~3 min) ==="
python -m pidrl.theory

echo "=== 3/6  evaluation, $SEEDS seeds (~4 min per path) ==="
python -m pidrl.run_experiments --n-seeds "$SEEDS" --paths $PATHS

echo "=== 4/6  statistics ==="
for m in mcte max_cte tv_omega; do python -m pidrl.analysis --metric "$m" >/dev/null; done
echo "wrote results/summary_*.csv and results/pairwise_*.csv"

echo "=== 5/6  figures ==="
python scripts/make_figures.py

echo "=== 6/6  poster ==="
python scripts/build_poster.py "$TEMPLATE" figures poster_draft.pptx

echo
echo "================ NUMBERS FOR THE POSTER ================"
python scripts/report_findings.py
echo
echo "Next: open poster_draft.pptx, paste the numbers above into the three findings,"
echo "fill [your school] / [full name], delete every PLACEHOLDER caption, add the QR code."
