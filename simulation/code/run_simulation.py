"""Simulation study (Section 5) and null-effect design (Section S5.2).

    python run_simulation.py main --n-sims 1000 --b-boot 500 --n-jobs 8   # result/main.csv.gz
    python run_simulation.py null --n-sims 1000 --b-boot 500 --n-jobs 8   # result/null.csv.gz
"""

import os

# One thread per worker process, set before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")   # forked workers on macOS

import argparse
import csv
import gzip
import multiprocessing as mp
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fit
import np_estimator as npe
from dgp import DGP, NULL_DGP, TYPE_COMBOS, Design, simulate_dataset, true_cate, x_values

RESULT_DIR = Path(__file__).resolve().parents[1] / "result"
N = 2000
DAGS = ("A1", "A2", "A3")
SEEDS = {"main": 20251017, "null": 20251019}
BOOT_OFFSET = {"main": 982451653, "null": 15485863}
FIELDS = ["dag", "xtype", "ttype", "ytype", "method", "rep", "x", "true", "estimate",
          "interval", "ci_lo", "ci_hi"]
OUTPUTS = {"main": "main.csv.gz", "null": "null.csv.gz"}

try:
    POOL_CTX = mp.get_context("fork")
except ValueError:
    POOL_CTX = mp.get_context()


def replicate_seeds(base_seed, spawn_key, n_reps):
    """Independent seeds for the replicates of one design."""
    ss = np.random.SeedSequence(base_seed, spawn_key=spawn_key)
    return [int(s.generate_state(1)[0]) for s in ss.spawn(int(n_reps))]


def stage_designs(stage):
    """(assumption, data types, spawn key) of each design in a stage; designs where completeness
    fails are left out."""
    if stage == "main":
        return [(dag, combo, (DAGS.index(dag), TYPE_COMBOS.index(combo)))
                for dag in DAGS for combo in TYPE_COMBOS
                if not npe.completeness_fails(Design(dag, *combo))]
    return [("A2", combo, (TYPE_COMBOS.index(combo),)) for combo in TYPE_COMBOS
            if not npe.completeness_fails(Design("A2", *combo))]


def build_tasks(stage, n_reps, b_boot, n_obs=N):
    """One task per replicate of every design in the stage."""
    tasks = []
    for dag, combo, key in stage_designs(stage):
        for rep, seed in enumerate(replicate_seeds(SEEDS[stage], key, n_reps)):
            tasks.append((stage, dag, *combo, rep, seed, int(b_boot), int(n_obs)))
    return tasks


def one_replicate(task):
    """Fit the estimators to one dataset and form their 95% intervals."""
    stage, dag, xtype, ttype, ytype, rep, seed, b_boot, n_obs = task
    dgp = NULL_DGP if stage == "null" else DGP()
    xvals = x_values(xtype)
    truth = [true_cate(Design(dag, xtype, ttype, ytype, x_ref=x), dgp) for x in xvals]
    data = simulate_dataset(Design(dag, xtype, ttype, ytype), N=int(n_obs), seed=seed, dgp=dgp)

    methods = fit.stage_methods(stage)
    theta = {}
    estimates, closed = fit.fit_all_methods(data, dag, xtype, ttype, ytype, xvals, seed,
                                            methods, theta_out=theta)
    boot_methods = tuple(m for m in methods if m in fit.REFITTED)
    rng = np.random.default_rng(int(seed) + BOOT_OFFSET[stage])
    boot = fit.bootstrap(data, dag, xtype, ttype, ytype, xvals, b_boot, rng, boot_methods,
                         warm=theta)

    rows = []
    for method in methods:
        for j, x in enumerate(xvals):
            if method in boot_methods:
                lo, hi = (fit.percentile_interval(boot[method], j, b_boot) if b_boot
                          else (float("nan"), float("nan")))
            else:
                lo, hi = (float(v[j]) for v in closed[method])
            rows.append({"dag": dag, "xtype": xtype, "ttype": ttype, "ytype": ytype,
                         "method": method, "rep": rep, "x": float(x), "true": float(truth[j]),
                         "estimate": float(estimates[method][j]),
                         "interval": fit.interval_kind(method), "ci_lo": lo, "ci_hi": hi})
    return rows


def run_tasks(worker, tasks, n_jobs, chunksize=1):
    """Run the tasks in n_jobs processes and collect the rows."""
    rows = []
    if n_jobs <= 1:
        for task in tasks:
            rows.extend(worker(task))
        return rows
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=POOL_CTX) as pool:
        for chunk in pool.map(worker, tasks, chunksize=chunksize):
            rows.extend(chunk)
    return rows


def write_rows(name, rows, fields=FIELDS):
    """Write rows to simulation/result/name (gzip-compressed when name ends in .gz)."""
    path = RESULT_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[write] {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("main", "null"))
    parser.add_argument("--n-sims", type=int, default=1000)
    parser.add_argument("--b-boot", type=int, default=500)
    parser.add_argument("--n-obs", type=int, default=N)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    warnings.simplefilter("ignore")

    tasks = build_tasks(args.stage, args.n_sims, args.b_boot, args.n_obs)
    print(f"[run] {args.stage}: {len(tasks)} replicates, n={args.n_obs}, B={args.b_boot}, "
          f"jobs={args.n_jobs}", flush=True)
    write_rows(OUTPUTS[args.stage], run_tasks(one_replicate, tasks, args.n_jobs))


if __name__ == "__main__":
    main()
