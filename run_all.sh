#!/bin/bash
# Recompute every result of the paper and rebuild the tables and figures.
#   bash run_all.sh [N_JOBS]
set -eo pipefail
cd "$(dirname "$0")"
J="${1:-8}"
(
    cd simulation/code
    python run_simulation.py main --n-jobs "$J"
    python run_simulation.py null --n-jobs "$J"
    python run_tuning.py --n-jobs "$J"
    python make_tables.py
    python identification.py
    python misspecification.py --n-jobs "$J"
)
(cd njcs && python run_njcs.py --n-jobs "$J")
