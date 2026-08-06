# Reproduction code

Identification and estimation of the conditional average treatment effect with
nonignorable missing covariates, treatment, and outcome.

This package reproduces every table and figure in the manuscript: the simulation study of
Section 5, the National Job Corps Study (NJCS) analysis of Section 6, and the supplementary
tables. All code is Python.

## Requirements

Python 3.10 or newer:

```bash
pip install -r requirements.txt
```

## Reproducing the results

To recompute everything from scratch and rebuild every table and the figure:

```bash
./run_all.sh
```

This runs at manuscript scale (1000 replicates for point estimation, 200 replicates x 500
resamples for inference, and for the NJCS 500 resamples over a 41-point sensitivity grid) and
takes several hours on 8 cores. Lower the scale for a quick check:

```bash
N_JOBS=4 SIM_N_SIMS=20 SIM_R_COV=5 SIM_B_BOOT=20 \
NJCS_BOOT_REPS=20 NJCS_SENS_POINTS=5 ./run_all.sh
```

The result CSVs from the manuscript run are included, so every table and the figure can be
rebuilt without recomputing anything:

```bash
cd simulation/code && python make_tables.py     # Tables 1-3, S1-S4
cd njcs && python run_njcs.py --tables-only     # Table 4, Table 5, Figure 3
```

## Layout

```text
simulation/code/dgp.py               data-generating process (Table S2)
simulation/code/np2sls.py            NP/2SLS estimator (Section 4.1)
simulation/code/estimators.py        Oracle, CCA, MI, Para, Para (full)
simulation/code/tuning.py            fixed NP/2SLS tuning (Table S1)
simulation/code/fit.py               one replicate: estimators, diagnostics, bootstrap
simulation/code/run_simulation.py    the three simulation stages (Section 5)
simulation/code/make_tables.py       all simulation tables
simulation/code/run_sieve_screen.py  tuning screen behind Table S1 (Section S5)

njcs/Jobcorpdata.csv                 NJCS analysis data
njcs/run_njcs.py                     NJCS analysis, bootstrap, tables, figure
```

The simulation stages and the result CSVs they write:

```text
python run_simulation.py point       result/point.csv            Tables 1 and 2
python run_simulation.py bootstrap   result/coverage.csv         Table 3
python run_simulation.py null        result/null_point.csv       Table S3
                                     result/null_bootstrap.csv   Table S4
```

The NJCS run writes njcs/profile_results.csv (Table 4, Figure 3) and
njcs/reference_results.csv (Table 5). Both analyses draw the same bootstrap resamples, so
the reference profile of Table 4 and the delta = 0 column of Table 5 agree by construction.

## Outputs in `Tab/`

```text
sim_benchmark_main.tex                    Table 1   all six estimators
sim_point_selfcensoring_main.tex          Table 2   Para and NP point estimation
sim_bootstrap_diagnostics_main.tex        Table 3   bootstrap inference, NP diagnostics
jobcorp_profiles_main.tex                 Table 4   profile-specific NJCS estimates
njcs_sensitivity_summary_table.tex        Table 5   reference-profile sensitivity
sim_np_tuning_choices.tex                 Table S1  fixed NP/2SLS tuning
sim_parameter_values.tex                  Table S2  simulation parameter values
sim_null_point_main.tex                   Table S3  null-effect point estimation
sim_null_bootstrap_diagnostics_main.tex   Table S4  null-effect bootstrap inference
jobcorp_profiles_forest.pdf               Figure 3  profile forest plot
```

## NP/2SLS tuning

Following Section S4, `simulation/code/tuning.py` fixes the tuning before the runs and holds
it across bootstrap resamples. The sieve dimensions and the compactness bound take the smallest
value in their insensitive range. The screen behind those choices supports Section S5 and is
not part of `run_all.sh`:

```bash
cd simulation/code
python run_sieve_screen.py --n-sims 1000 --n-jobs 8
```
