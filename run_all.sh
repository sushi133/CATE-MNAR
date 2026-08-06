#!/usr/bin/env bash
# Recompute every manuscript result from scratch, then rebuild all tables and the figure.
# This overwrites the stored result CSVs and everything in Tab/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Manuscript-scale defaults. Override any of these to run a smaller check.
N_JOBS="${N_JOBS:-8}"
SIM_N_SIMS="${SIM_N_SIMS:-1000}"
SIM_R_COV="${SIM_R_COV:-200}"
SIM_B_BOOT="${SIM_B_BOOT:-500}"
NJCS_BOOT_REPS="${NJCS_BOOT_REPS:-500}"
NJCS_SENS_POINTS="${NJCS_SENS_POINTS:-41}"

# Section 5: the simulation study. Writes Tables 1-3 and S1-S4.
cd "$ROOT/simulation/code"
python run_simulation.py point     --n-sims "$SIM_N_SIMS" --n-jobs "$N_JOBS"
python run_simulation.py bootstrap --r-cov "$SIM_R_COV" --b-boot "$SIM_B_BOOT" --n-jobs "$N_JOBS"
python run_simulation.py null      --n-sims "$SIM_N_SIMS" --r-cov "$SIM_R_COV" \
                                   --b-boot "$SIM_B_BOOT" --n-jobs "$N_JOBS"
python make_tables.py

# Section 6: the NJCS analysis. Writes Tables 4 and 5 and Figure 3.
cd "$ROOT/njcs"
python run_njcs.py --boot-reps "$NJCS_BOOT_REPS" --sens-points "$NJCS_SENS_POINTS" \
                   --n-jobs "$N_JOBS"

echo "All manuscript tables and the figure regenerated in $ROOT/Tab"
