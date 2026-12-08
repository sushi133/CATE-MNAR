"""One replicate of the simulation: the estimators and their intervals (Section 5.1)."""

import numpy as np

import np_estimator as npe
import parametric as par
from dgp import Design

METHODS = ("Oracle", "CCA", "MI", "NP", "Para", "Para (full)")
NULL_METHODS = ("NP", "Para")
REFITTED = ("NP", "Para", "Para (full)")                         # bootstrapped
MI_SEED_OFFSET = 104729


def stage_methods(stage):
    """The estimators computed in a stage ("main" or "null")."""
    return NULL_METHODS if stage == "null" else METHODS


def interval_kind(method):
    """Interval label in the result files."""
    return {"Oracle": "wald", "CCA": "wald", "MI": "rubin"}.get(method, "bootstrap")


def _nan(k):
    return np.full(k, np.nan)


def _cate_at(beta_fn, ytype, xvals):
    """CATE at each covariate value from a fit; NaN if the fit fails."""
    try:
        beta = beta_fn()
        return np.asarray([par.cate_from_beta(ytype, beta, x) for x in xvals], float)
    except Exception:
        return _nan(len(xvals))


# Point estimates

def fit_methods(data, dag, xtype, ttype, ytype, xvals, methods, warm=None, theta_out=None):
    """Estimates of NP, Para and Para (full); warm gives starting values, and theta_out receives
    the parameters of Para (full)."""
    out = {}
    if "NP" in methods:
        try:
            out["NP"] = npe.estimate(data, Design(dag, xtype, ttype, ytype), xvals)
        except Exception:
            out["NP"] = _nan(len(xvals))
    if "Para" in methods:
        if dag == "A1":
            # Assumption 1: complete-case fit
            out["Para"] = _cate_at(lambda: par.cca_fit(ytype, data["T_obs"], data["X_obs"],
                                                       data["Y_obs"])[0], ytype, xvals)
        else:
            out["Para"] = _cate_at(lambda: par.para_beta(xtype, ttype, ytype, dag,
                                                         data["T_obs"], data["X_obs"],
                                                         data["Y_obs"], data["RY"]),
                                   ytype, xvals)
    if "Para (full)" in methods:
        start = (warm or {}).get("Para (full)")

        def full_beta():
            beta, theta = par.joint_mle_beta(xtype, ttype, ytype, dag, data["T_obs"],
                                             data["X_obs"], data["Y_obs"], data["RX"],
                                             data["RT"], data["RY"], start=start,
                                             return_theta=True)
            if theta_out is not None:
                theta_out["Para (full)"] = theta
            return beta

        out["Para (full)"] = _cate_at(full_beta, ytype, xvals)
    return out


def fit_all_methods(data, dag, xtype, ttype, ytype, xvals, seed, methods=METHODS,
                    theta_out=None):
    """Estimates of all methods, and the Wald and Rubin intervals of Oracle, CCA and MI."""
    k = len(xvals)
    out = fit_methods(data, dag, xtype, ttype, ytype, xvals,
                      tuple(m for m in methods if m in REFITTED), theta_out=theta_out)
    intervals = {}

    def analytic(name, fit_fn, interval_fn):
        if name not in methods:
            return
        try:
            est, ci = interval_fn(*fit_fn())
        except Exception:
            est, ci = _nan(k), (_nan(k), _nan(k))
        out[name], intervals[name] = est, ci

    def wald(beta, cov):
        est = np.asarray([par.cate_from_beta(ytype, beta, x) for x in xvals], float)
        return est, par.wald_intervals(ytype, beta, cov, xvals)[:2]

    analytic("Oracle", lambda: par.oracle_fit(ytype, data["T"], data["X"], data["Y"]), wald)
    analytic("CCA", lambda: par.cca_fit(ytype, data["T_obs"], data["X_obs"], data["Y_obs"]),
             wald)
    rng = np.random.default_rng(
        int(np.random.default_rng(int(seed) + MI_SEED_OFFSET).integers(0, 2 ** 32 - 1, size=2)[1]))

    def rubin(betas, covs):
        bbar = np.mean(np.stack(betas, axis=0), axis=0)
        est = np.asarray([par.cate_from_beta(ytype, bbar, x) for x in xvals], float)
        return est, par.rubin_intervals(ytype, betas, covs, len(data["X_obs"]), xvals)[:2]

    analytic("MI", lambda: par.mi_fits(xtype, ttype, ytype, data["T_obs"], data["X_obs"],
                                       data["Y_obs"], rng), rubin)
    return out, intervals


# Bootstrap (Section 4.3)

def resample(data, rng):
    idx = rng.integers(0, len(data["X"]), size=len(data["X"]))
    return {k: np.asarray(v)[idx].copy() for k, v in data.items()}


def bootstrap(data, dag, xtype, ttype, ytype, xvals, b_boot, rng, methods, warm=None):
    """Refit the methods on b_boot resamples, with the NP tuning held fixed."""
    boot = {m: [] for m in methods}
    for _ in range(int(b_boot)):
        rep = fit_methods(resample(data, rng), dag, xtype, ttype, ytype, xvals, methods,
                          warm=warm)
        for m in methods:
            boot[m].append(rep[m])
    return boot


def percentile_interval(boot_values, j, b_boot, level=0.95):
    """Percentile interval at the j-th covariate value; NaN if fewer than min(20, b_boot)
    resamples give an estimate."""
    bj = np.vstack(boot_values)[:, j]
    bj = bj[np.isfinite(bj)]
    if bj.size < min(20, int(b_boot)):
        return float("nan"), float("nan")
    lo, hi = np.quantile(bj, [0.5 - level / 2.0, 0.5 + level / 2.0])
    return float(lo), float(hi)
