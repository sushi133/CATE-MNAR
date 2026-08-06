"""One replicate of the simulation: the estimators, the NP diagnostics, and the bootstrap.

Every stage of run_simulation.py routes through this module, so all tables are built from the
same estimator code and the same fixed tuning. An estimator that fails to fit on a degenerate
sample records NaN for that replicate, and the summaries in make_tables.py skip those entries.
"""

import numpy as np

import estimators as est
import np2sls
from dgp import Design
from tuning import POLICY

# The NP diagnostics reported in the manuscript.
DIAG_KEYS = ["rel_resid_norm", "weight_q99", "raw_oob_frac"]

METHODS = ("Oracle", "CCA", "MI", "NP", "Para", "Para (full)")
PROPOSED = ("NP", "Para")

# The multiple-imputation draws use their own stream, keyed on the replicate seed.
MI_SEED_OFFSET = 104729


def empty_diag():
    """Blank diagnostics, used where the NP fit does not apply."""
    return {k: float("nan") for k in DIAG_KEYS}


def mi_seed(seed):
    """A seed for the MI draws, derived from the replicate seed."""
    rng = np.random.default_rng(int(seed) + MI_SEED_OFFSET)
    return int(rng.integers(0, 2 ** 32 - 1, size=2)[1])


def _cate_at(beta_fn, ytype, xvals):
    """The CATE at every reported covariate value, from fitted outcome coefficients.
    A model that fails to fit contributes NaN rather than stopping the replicate."""
    try:
        beta = beta_fn()
        return np.asarray([est.cate_from_beta(ytype, beta, x) for x in xvals], float)
    except Exception:
        return np.full(len(xvals), np.nan)


def estimate_np(data, dag, xtype, ttype, ytype, xvals, collect_diag=False):
    """NP/2SLS: an unweighted complete-case regression under Assumption 1, and a
    response-odds-reweighted one under Assumptions 2 and 3."""
    diag = empty_diag()
    try:
        step2_hp, b_out = POLICY[(dag, xtype, ttype, ytype)]
        design = Design(dag, xtype, ttype, ytype)
        Xo, To, Yo = data["X_obs"], data["T_obs"], data["Y_obs"]
        cc = ((data["RX"] == 1) & (data["RT"] == 1) & (data["RY"] == 1)
              & np.isfinite(Xo) & np.isfinite(To) & np.isfinite(Yo))

        if dag == "A1":
            w = np.ones(int(np.sum(cc)), float)
        else:
            model = np2sls.fit_step2_model(data, design, step2_hp)
            w_raw, cc = np2sls.complete_case_weights(model, data, design)
            w_proj = np2sls.project_weights(w_raw, cc)
            if collect_diag:
                w_unconstrained, _ = np2sls.complete_case_weights(model, data, design,
                                                                  unconstrained=True)
                diag["rel_resid_norm"] = model.rel_resid_norm
                diag.update(np2sls.weight_diagnostics(w_unconstrained, w_proj, cc))
            w = w_proj[cc]

        out = np.asarray([
            np2sls.cate_from_data(Xo[cc], To[cc], Yo[cc], w,
                                  Design(dag, xtype, ttype, ytype, x_ref=float(x)), b_out)
            for x in xvals
        ], float)
        return out, diag
    except Exception:
        return np.full(len(xvals), np.nan), diag


def fit_proposed(data, dag, xtype, ttype, ytype, xvals, collect_diag):
    """The two proposed estimators, NP and Para."""
    np_est, diag = estimate_np(data, dag, xtype, ttype, ytype, xvals, collect_diag=collect_diag)
    para = _cate_at(lambda: est.em_subset_beta(xtype, ttype, ytype, dag, data["T_obs"],
                                               data["X_obs"], data["Y_obs"], data["RY"]),
                    ytype, xvals)
    return {"NP": np_est, "Para": para}, diag


def fit_all_methods(data, dag, xtype, ttype, ytype, xvals, seed):
    """All six estimators of Table 1 on one replicate, plus the NP diagnostics."""
    rng = np.random.default_rng(mi_seed(seed))
    out, diag = fit_proposed(data, dag, xtype, ttype, ytype, xvals, collect_diag=True)
    out["Oracle"] = _cate_at(lambda: est.oracle_beta(ytype, data["T"], data["X"], data["Y"]),
                             ytype, xvals)
    out["CCA"] = _cate_at(lambda: est.cca_beta(ytype, data["T_obs"], data["X_obs"],
                                               data["Y_obs"]), ytype, xvals)
    out["MI"] = _cate_at(lambda: est.mi_beta(xtype, ttype, ytype, data["T_obs"], data["X_obs"],
                                             data["Y_obs"], rng), ytype, xvals)
    out["Para (full)"] = _cate_at(lambda: est.em_joint_beta(xtype, ttype, ytype, dag,
                                                            data["T_obs"], data["X_obs"],
                                                            data["Y_obs"], data["RX"],
                                                            data["RT"], data["RY"]),
                                  ytype, xvals)
    return out, diag


# Bootstrap (Section 4.3)

def resample(data, rng):
    """One nonparametric bootstrap resample of the incomplete observations."""
    n = len(data["X"])
    idx = rng.integers(0, n, size=n)
    return {k: np.asarray(v)[idx].copy() for k, v in data.items()}


def bootstrap(data, dag, xtype, ttype, ytype, xvals, b_boot, rng):
    """The pointwise bootstrap of Section 4.3: reapply the full analysis rule to each
    resample of the incomplete observations, holding the NP tuning fixed across resamples."""
    boot = {m: [] for m in PROPOSED}
    for _ in range(int(b_boot)):
        rep, _ = fit_proposed(resample(data, rng), dag, xtype, ttype, ytype, xvals,
                              collect_diag=False)
        for method in PROPOSED:
            boot[method].append(rep[method])
    return boot


def percentile_ci(boot_values, j, true_value, b_boot):
    """Length and coverage of the 95% bootstrap percentile interval at one covariate value.
    Returns NaN when too few resamples are finite."""
    bj = np.vstack(boot_values)[:, j]
    bj = bj[np.isfinite(bj)]
    if bj.size < min(20, int(b_boot)):
        return float("nan"), float("nan")
    lo, hi = np.quantile(bj, [0.025, 0.975])
    return float(hi - lo), float(lo <= true_value <= hi)
