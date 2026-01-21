"""Baseline grid simulations (Oracle/CCA/MI/Para).
Run: python run_grid.py
Writes: grid_pct.pkl, grid_diff.pkl
"""


from __future__ import annotations

from grid_core import run_grid, save_pkl



# Settings

CFG = {
    "seed": 20251017,
    "N": 1000,
    "n_sims": 500,
    "m_imp": 5,
    "cycles": 4,
    "mi_variants": "both",
    "mnar_scale": 2.0,
    "x_ref_bin": 1.0,
    "x_ref_cont": 0.0,
    "t0": 0.0,
    "t1": 1.0,
    "K": 12,
    "max_iter": 30,
    "tol": 1e-4,
}

DAGS = ["A1", "A2", "A3"]
SUBSET_KW = {"K": CFG["K"], "max_iter": CFG["max_iter"], "tol": CFG["tol"]}
JOINT_KW = {"K": CFG["K"], "max_iter": CFG["max_iter"], "tol": CFG["tol"]}

N_JOBS = 8


def _meta(metric: str, dgp: str, dags_run: list[str]) -> dict:
    return {
        "metric": metric,
        "dgp": dgp,
        "dags": DAGS,
        "dags_run": dags_run,
        "seed": CFG["seed"],
        "N": CFG["N"],
        "n_sims": CFG["n_sims"],
        "mnar_scale": CFG["mnar_scale"],
        "m_imp": CFG["m_imp"],
        "cycles": CFG["cycles"],
        "mi_variants": CFG["mi_variants"],
        "x_ref_bin": CFG["x_ref_bin"],
        "x_ref_cont": CFG["x_ref_cont"],
        "t0": CFG["t0"],
        "t1": CFG["t1"],
        "subset_kwargs": dict(SUBSET_KW),
        "joint_kwargs": dict(JOINT_KW),
    }



# Run

def main() -> None:
    pct_rows = run_grid(
        N=CFG["N"],
        n_sims=CFG["n_sims"],
        seed=CFG["seed"],
        dags_all=DAGS,
        dags_run=DAGS,
        metric="pct",
        dgp="alt",
        m_imp=CFG["m_imp"],
        cycles=CFG["cycles"],
        mi_variants=CFG["mi_variants"],
        subset_kwargs=SUBSET_KW,
        joint_kwargs=JOINT_KW,
        mnar_scale=CFG["mnar_scale"],
        x_ref_bin=CFG["x_ref_bin"],
        x_ref_cont=CFG["x_ref_cont"],
        t0=CFG["t0"],
        t1=CFG["t1"],
        n_jobs=N_JOBS,
    )
    for r in pct_rows:
        r["N"] = CFG["N"]
    save_pkl(pct_rows, "grid_pct.pkl", _meta("pct", "alt", DAGS))

    diff_rows = run_grid(
        N=CFG["N"],
        n_sims=CFG["n_sims"],
        seed=CFG["seed"],
        dags_all=DAGS,
        dags_run=["A2"],
        metric="diff",
        dgp="null",
        m_imp=CFG["m_imp"],
        cycles=CFG["cycles"],
        mi_variants=CFG["mi_variants"],
        subset_kwargs=SUBSET_KW,
        joint_kwargs=JOINT_KW,
        mnar_scale=CFG["mnar_scale"],
        x_ref_bin=CFG["x_ref_bin"],
        x_ref_cont=CFG["x_ref_cont"],
        t0=CFG["t0"],
        t1=CFG["t1"],
        n_jobs=N_JOBS,
    )
    for r in diff_rows:
        r["N"] = CFG["N"]
    save_pkl(diff_rows, "grid_diff.pkl", _meta("diff", "null", ["A2"]))


if __name__ == "__main__":
    main()
