"""The simulation study of Section 5, in three stages.

    python run_simulation.py point     --n-sims 1000 --n-jobs 8
    python run_simulation.py bootstrap --r-cov 200 --b-boot 500 --n-jobs 8
    python run_simulation.py null      --n-sims 1000 --r-cov 200 --b-boot 500 --n-jobs 8

    point      all six estimators, all 24 cells         -> result/point.csv
               (Tables 1 and 2)
    bootstrap  NP and Para under Assumptions 2 and 3,
               with the bootstrap of Section 4.3        -> result/coverage.csv
               (Table 3)
    null       the null-effect design of Theorem 2 (ii) -> result/null_point.csv
                                                          result/null_bootstrap.csv
               (Tables S3 and S4)
"""

import os

# Cap the BLAS thread count before numpy loads, so parallelism is controlled by the process
# pool alone. Other modules import this one first for the same reason.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import argparse
import csv
import multiprocessing as mp
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fit
from dgp import DGP, NULL_DGP, TYPE_COMBOS, Design, simulate_dataset, true_cate, x_values

RESULT_DIR = Path(__file__).resolve().parents[1] / "result"

N = 1000
DAGS = ("A1", "A2", "A3")

# Dataset seeds.
SEED = 20251017
NULL_POINT_SEED = 20251019
NULL_BOOT_SEED = 20251023

BOOT_OFFSET = 982451653
NULL_BOOT_OFFSET = 15485863

BASE_FIELDS = ["dag", "xtype", "ttype", "ytype", "method", "rep", "x", "true", "estimate"]
POINT_FIELDS = [*BASE_FIELDS, *fit.DIAG_KEYS]
BOOT_FIELDS = [*BASE_FIELDS, "ci_length", "covered", *fit.DIAG_KEYS]

# The fork context keeps the workers reproducible and avoids a spawn-time crash on macOS.
try:
    mp.set_start_method("fork", force=True)
    POOL_CTX = mp.get_context("fork")
except (ValueError, RuntimeError):
    POOL_CTX = mp.get_context()


# One replicate

def replicate_seeds(base_seed, spawn_key, n_reps):
    """Independent seeds for one cell, so a cell reproduces regardless of how the work
    is split across processes."""
    ss = np.random.SeedSequence(base_seed, spawn_key=spawn_key)
    return [int(s.generate_state(1)[0]) for s in ss.spawn(int(n_reps))]


def one_replicate(task):
    """Draw the dataset, fit the estimators, and, in the bootstrap stages, form the
    pointwise percentile intervals."""
    stage, dag, xtype, ttype, ytype, rep, seed, b_boot = task
    null = stage.startswith("null")
    dgp = NULL_DGP if null else DGP()

    xvals = x_values(xtype)
    truth = [true_cate(Design(dag, xtype, ttype, ytype, x_ref=x), dgp) for x in xvals]
    data = simulate_dataset(Design(dag, xtype, ttype, ytype), N=N, seed=seed, dgp=dgp)

    if stage == "point":
        methods = fit.METHODS
        estimates, np_diag = fit.fit_all_methods(data, dag, xtype, ttype, ytype, xvals, seed)
    else:
        methods = fit.PROPOSED
        estimates, np_diag = fit.fit_proposed(data, dag, xtype, ttype, ytype, xvals,
                                              collect_diag=True)

    if b_boot:
        offset = NULL_BOOT_OFFSET if null else BOOT_OFFSET
        rng = np.random.default_rng(int(seed) + offset)
        boot = fit.bootstrap(data, dag, xtype, ttype, ytype, xvals, b_boot, rng)

    rows = []
    for method in methods:
        # The diagnostics are a property of the NP fit, so they are blank elsewhere.
        diag = np_diag if method == "NP" else fit.empty_diag()
        for j, x in enumerate(xvals):
            row = {
                "dag": dag, "xtype": xtype, "ttype": ttype, "ytype": ytype,
                "method": method, "rep": rep, "x": float(x),
                "true": float(truth[j]), "estimate": float(estimates[method][j]),
            }
            if b_boot:
                length, covered = fit.percentile_ci(boot[method], j, truth[j], b_boot)
                row.update({"ci_length": length, "covered": covered})
            row.update({k: float(diag[k]) for k in fit.DIAG_KEYS})
            rows.append(row)
    return rows


# Running the stages

def build_tasks(stage, dags, base_seed, n_reps, b_boot):
    """One task per replicate of every cell in the stage. The spawn key identifies the cell,
    so a cell draws the same datasets however the work is split across processes."""
    tasks = []
    for dag in dags:
        for combo in TYPE_COMBOS:
            key = ((DAGS.index(dag), TYPE_COMBOS.index(combo)) if not stage.startswith("null")
                   else (TYPE_COMBOS.index(combo),))
            for rep, seed in enumerate(replicate_seeds(base_seed, key, n_reps)):
                tasks.append((stage, dag, *combo, rep, seed, b_boot))
    return tasks


def run_tasks(worker, tasks, n_jobs, chunksize=4):
    """Run the tasks in parallel, or in this process when n_jobs is one."""
    rows = []
    if n_jobs <= 1:
        for task in tasks:
            rows.extend(worker(task))
        return rows
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=POOL_CTX) as pool:
        for chunk in pool.map(worker, tasks, chunksize=chunksize):
            rows.extend(chunk)
    return rows


def write_csv(name, fields, rows):
    """Write one result CSV to simulation/result/."""
    path = RESULT_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[write] {path}")


def run(stage, dags, base_seed, n_reps, b_boot, n_jobs, out_csv, fields):
    """Run one stage end to end and write its result CSV."""
    tasks = build_tasks(stage, dags, base_seed, n_reps, b_boot)
    print(f"[run] {stage}: {len(dags) * len(TYPE_COMBOS)} cells, R={n_reps}, "
          f"B={b_boot}, jobs={n_jobs}", flush=True)
    rows = run_tasks(one_replicate, tasks, n_jobs, chunksize=8 if not b_boot else 2)
    write_csv(out_csv, fields, rows)


def main():
    """Run the requested stage at the requested scale and write its result CSVs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("point", "bootstrap", "null"))
    parser.add_argument("--n-sims", type=int, default=1000)
    parser.add_argument("--r-cov", type=int, default=200)
    parser.add_argument("--b-boot", type=int, default=500)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    warnings.simplefilter("ignore", UserWarning)
    warnings.simplefilter("ignore", RuntimeWarning)

    if args.stage == "point":
        run("point", DAGS, SEED, args.n_sims, 0, args.n_jobs, "point.csv", POINT_FIELDS)
    elif args.stage == "bootstrap":
        run("bootstrap", ("A2", "A3"), SEED, args.r_cov, args.b_boot, args.n_jobs,
            "coverage.csv", BOOT_FIELDS)
    else:
        # The null design is run under Assumption 2, where Theorem 2 (ii) applies.
        run("null_point", ("A2",), NULL_POINT_SEED, args.n_sims, 0, args.n_jobs,
            "null_point.csv", POINT_FIELDS)
        run("null_bootstrap", ("A2",), NULL_BOOT_SEED, args.r_cov, args.b_boot, args.n_jobs,
            "null_bootstrap.csv", BOOT_FIELDS)


if __name__ == "__main__":
    main()
