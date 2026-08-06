"""Sieve screen behind the fixed NP/2SLS tuning (Section S5).

Sweeps the sieve dimensions J_y and J_w and the compactness bound B over the cells where the
sieve is active, and reports the NP point-estimation error at each grid point. A flat profile
over a range means the cell is insensitive to the exact value, so the smallest value in that
range is fixed in tuning.py (Table S1).

The screen supports the tuning discussion in Section S5 and produces no table or figure,
so it is not part of run_all.sh.

    python run_sieve_screen.py --n-sims 1000 --n-jobs 8

Writes result/screen_sieve.csv.
"""

import run_simulation  # imported first, to cap the BLAS thread count before numpy loads

import argparse
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

import np2sls
from dgp import DGP, TYPE_COMBOS, Design, simulate_dataset, true_cate, x_values
from run_simulation import DAGS, N, RESULT_DIR, SEED, replicate_seeds, run_tasks
from tuning import POLICY, uses_compactness_bound, uses_conditioning_sieve, uses_outcome_sieve

GRID = {"J_y": [5, 7, 9, 11], "J_w": [3, 5, 7, 9], "B": [100.0, 200.0, 400.0, 800.0]}
GRID_COLS = ("J_y", "J_w", "B")


def one_replicate(task):
    """One NP fit at one grid point, returning the error against the true CATE."""
    dag, xtype, ttype, ytype, seed, grid = task
    xvals = x_values(xtype)
    design = Design(dag, xtype, ttype, ytype)
    truth = np.asarray([true_cate(Design(dag, xtype, ttype, ytype, x_ref=x), DGP())
                        for x in xvals], float)
    data = simulate_dataset(design, N=N, seed=seed, dgp=DGP())

    step2, b_out = POLICY[(dag, xtype, ttype, ytype)]
    step2 = replace(step2, J=int(grid["J_y"]), J_w=int(grid["J_w"]), B=float(grid["B"]))

    try:
        model = np2sls.fit_step2_model(data, design, step2)
        w_raw, cc = np2sls.complete_case_weights(model, data, design)
        w = np2sls.project_weights(w_raw, cc)
        est = np.asarray([
            np2sls.cate_from_data(data["X_obs"][cc], data["T_obs"][cc], data["Y_obs"][cc], w[cc],
                                  Design(dag, xtype, ttype, ytype, x_ref=x), b_out)
            for x in xvals
        ], float)
    except Exception:
        est = np.full(len(xvals), np.nan)

    err = est - truth
    return [{"dag": dag, "xtype": xtype, "ttype": ttype, "ytype": ytype, **grid,
             "pb": (100.0 * err / truth).tolist(), "err": err.tolist()}]


def grid_points(dag, xtype, ttype, ytype):
    """The grid values swept in one cell. A dimension that is solved exactly rather than by
    a sieve is held at its Table S1 value."""
    if not uses_compactness_bound(dag, xtype, ttype, ytype):
        return []
    step2, _ = POLICY[(dag, xtype, ttype, ytype)]
    jy = GRID["J_y"] if uses_outcome_sieve(ytype) else [step2.J]
    jw = GRID["J_w"] if uses_conditioning_sieve(dag, xtype, ttype) else [step2.J_w]
    return [{"J_y": y, "J_w": w, "B": b} for y in jy for w in jw for b in GRID["B"]]


def main():
    """Sweep the grid in every sieve-active cell and summarize the spread of the error."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-sims", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    warnings.simplefilter("ignore", RuntimeWarning)

    tasks = []
    for dag in ("A2", "A3"):
        for combo in TYPE_COMBOS:
            points = grid_points(dag, *combo)
            if not points:
                continue
            seeds = replicate_seeds(SEED, (DAGS.index(dag), TYPE_COMBOS.index(combo)), args.n_sims)
            tasks += [(dag, *combo, seed, grid) for grid in points for seed in seeds]

    print(f"[run] sieve screen: {len(tasks)} fits, jobs={args.n_jobs}", flush=True)
    recs = run_tasks(one_replicate, tasks, args.n_jobs, chunksize=16)

    rows = []
    for key, sub in pd.DataFrame(recs).groupby(["dag", "xtype", "ttype", "ytype", *GRID_COLS]):
        pb = np.array([v for lst in sub["pb"] for v in lst], float)
        err = np.array([v for lst in sub["err"] for v in lst], float)
        rows.append({
            **dict(zip(["dag", "xtype", "ttype", "ytype", *GRID_COLS], key)),
            "n_sims": args.n_sims,
            "mean_pb": float(np.nanmean(pb)),
            "rmspe": float(np.sqrt(np.nanmean(pb ** 2))),
            "rmse": float(np.sqrt(np.nanmean(err ** 2))),
        })
    out = pd.DataFrame(rows).sort_values(["dag", "xtype", "ttype", "ytype", *GRID_COLS])
    path = RESULT_DIR / "screen_sieve.csv"
    out.to_csv(path, index=False)
    print(f"[write] {path}")

    print("\nSpread of the mean percent bias across the grid, per cell:")
    for (dag, xt, tt, yt), sub in out.groupby(["dag", "xtype", "ttype", "ytype"]):
        code = "/".join(v[0].upper() for v in (xt, tt, yt))
        best = sub.loc[sub["rmse"].idxmin()]
        span = f"[{sub['mean_pb'].min():+.1f}, {sub['mean_pb'].max():+.1f}]"
        chosen = ", ".join(f"{c}={best[c]:g}" for c in GRID_COLS)
        print(f"  {dag} {code}: mean PB in {span}; lowest RMSE at {chosen}")


if __name__ == "__main__":
    main()
