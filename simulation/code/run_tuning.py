"""Sensitivity of NP to its fixed tuning (Section S5.1): J_y, J_w and kappa on a grid
(result/tuning.csv), and K_z, K_w and b_out one at a time (result/tuning_extra.csv).

    python run_tuning.py --n-sims 1000 --n-jobs 8 [--part grid|oat|all]
"""

import run_simulation as rs  # imported before numpy, so each worker process uses one thread

import argparse
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

import np_estimator as npe
from dgp import DGP, Design, simulate_dataset, true_cate, x_values

GRID = {"J_y": (2, 3, 4), "J_w": (2, 3), "kappa": (0.1, 1.0, 10.0)}
# b_out as multiples of its fixed level
OAT = {"K_z": (3, 5), "K_w": (2, 4), "b_out": (0.5, 2.0)}


def active(dag, xtype, ttype, ytype):
    """Tuning parameters that change the fit in a design."""
    wtype = xtype if dag == "A2" else ttype
    return {"J_y": ytype == "cont", "J_w": wtype == "cont",
            "kappa": ytype == "cont" or wtype == "cont"}


def grid_points(dag, xtype, ttype, ytype):
    """The grid of a design; inactive parameters stay at their fixed values."""
    act = active(dag, xtype, ttype, ytype)
    if not any(act.values()):
        return []
    vals = {k: GRID[k] if act[k] else (getattr(npe.TUNING, k),) for k in GRID}
    return [{"J_y": a, "J_w": b, "kappa": c}
            for a in vals["J_y"] for b in vals["J_w"] for c in vals["kappa"]]


def oat_points(dag, xtype, ttype, ytype):
    """The fixed tuning, then K_z, K_w and b_out changed one at a time (when they apply). Each
    setting is (parameter, value, changes to the fixed tuning, b_out)."""
    design = Design(dag, xtype, ttype, ytype)
    if dag == "A1" or npe.is_exact(design):
        return []
    wtype, ztype = npe.roles(design)
    b0 = npe.outcome_smoothing(xtype, ttype, ytype)
    points = [("fixed", np.nan, {}, b0)]
    if ztype == "cont":
        points += [("K_z", float(v), {"K_z": v}, b0) for v in OAT["K_z"]]
    if wtype == "cont":
        points += [("K_w", float(v), {"K_w": v}, b0) for v in OAT["K_w"]]
    points += [("b_out", m * b0, {}, m * b0) for m in OAT["b_out"]]
    return points


def _truth_and_data(dag, xtype, ttype, ytype, seed):
    design = Design(dag, xtype, ttype, ytype)
    xvals = x_values(xtype)
    truth = np.asarray([true_cate(Design(dag, xtype, ttype, ytype, x_ref=x), DGP())
                        for x in xvals])
    return design, xvals, truth, simulate_dataset(design, N=rs.N, seed=seed, dgp=DGP())


def one_fit(task):
    """NP with one setting from grid_points on one replicate: the errors against the true CATE."""
    dag, xtype, ttype, ytype, seed, point = task
    design, xvals, truth, data = _truth_and_data(dag, xtype, ttype, ytype, seed)
    try:
        est = npe.estimate(data, design, xvals, hp=replace(npe.TUNING, **point))
    except Exception:
        est = np.full(len(xvals), np.nan)
    return [{"dag": dag, "xtype": xtype, "ttype": ttype, "ytype": ytype, **point,
             "pb": list(100.0 * (est - truth) / truth), "err": list(est - truth)}]


def one_fit_oat(task):
    """NP with one setting from oat_points on one replicate: the errors at each covariate value."""
    dag, xtype, ttype, ytype, seed, (param, value, changes, b_out) = task
    design, xvals, truth, data = _truth_and_data(dag, xtype, ttype, ytype, seed)
    try:
        est = npe.estimate(data, design, xvals, hp=replace(npe.TUNING, **changes), b_out=b_out)
    except Exception:
        est = np.full(len(xvals), np.nan)
    return [{"dag": dag, "xtype": xtype, "ttype": ttype, "ytype": ytype, "parameter": param,
             "value": value, "x": float(x), "pb": float(100.0 * (e - t) / t),
             "err": float(e - t)} for x, e, t in zip(xvals, est, truth)]


def run_grid(n_sims, n_jobs):
    tasks = []
    for dag, combo, key in rs.stage_designs("main"):
        points = grid_points(dag, *combo) if dag != "A1" else []
        seeds = rs.replicate_seeds(rs.SEEDS["main"], key, n_sims) if points else []
        tasks += [(dag, *combo, seed, point) for point in points for seed in seeds]
    print(f"[run] tuning sensitivity, grid: {len(tasks)} fits, jobs={n_jobs}", flush=True)
    recs = pd.DataFrame(rs.run_tasks(one_fit, tasks, n_jobs, chunksize=16))

    rows = []
    keys = ["dag", "xtype", "ttype", "ytype", *GRID]
    for key, sub in recs.groupby(keys):
        pb = np.concatenate(sub["pb"].to_list())
        err = np.concatenate(sub["err"].to_list())
        rows.append({**dict(zip(keys, key)), "n_sims": n_sims,
                     "mean_pb": float(np.nanmean(pb)),
                     "rmse": float(np.sqrt(np.nanmean(err ** 2)))})
    rs.write_rows("tuning.csv", rows, fields=[*keys, "n_sims", "mean_pb", "rmse"])


def run_oat(n_sims, n_jobs):
    tasks = []
    for dag, combo, key in rs.stage_designs("main"):
        points = oat_points(dag, *combo)
        seeds = rs.replicate_seeds(rs.SEEDS["main"], key, n_sims) if points else []
        tasks += [(dag, *combo, seed, point) for point in points for seed in seeds]
    print(f"[run] tuning sensitivity, one at a time: {len(tasks)} fits, jobs={n_jobs}",
          flush=True)
    recs = pd.DataFrame(rs.run_tasks(one_fit_oat, tasks, n_jobs, chunksize=32))

    rows = []
    keys = ["dag", "xtype", "ttype", "ytype", "parameter", "value"]
    for key, sub in recs.groupby(keys, dropna=False, sort=False):
        by_x = sub.groupby("x")
        ratio = by_x["err"].apply(lambda e: abs(np.nanmean(e)) / np.nanstd(e, ddof=1))
        rows.append({**dict(zip(keys, key)), "n_sims": n_sims,
                     "mean_pb": float(np.nanmean(sub["pb"])),
                     "abs_pb": float(by_x["pb"].mean().abs().mean()),
                     "rmse": float(np.sqrt(np.nanmean(sub["err"] ** 2))),
                     "bias_sd_max": float(ratio.max())})
    rs.write_rows("tuning_extra.csv", rows,
                  fields=[*keys, "n_sims", "mean_pb", "abs_pb", "rmse", "bias_sd_max"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-sims", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--part", choices=("grid", "oat", "all"), default="all")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    if args.part in ("grid", "all"):
        run_grid(args.n_sims, args.n_jobs)
    if args.part in ("oat", "all"):
        run_oat(args.n_sims, args.n_jobs)


if __name__ == "__main__":
    main()
