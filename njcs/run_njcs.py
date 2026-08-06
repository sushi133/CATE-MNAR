"""National Job Corps Study analysis (Section 6).

The outcome is weekly earnings at 48 months, the treatment is credential attainment at 30
months, and the baseline covariates are categorical. Earnings have a point mass at zero,
so we use the two-part model of Section 6.2,

    E(Y | T=t, X=x) = p(t, x) * m(t, x),   D = I(Y > 0),

with p(t, x) = P(D=1 | T=t, X=x) and m(t, x) = E(Y | D=1, T=t, X=x). Missingness depends on Y
only through D, so m needs no correction and is fitted on the complete cases with Y > 0. Only p
is corrected for outcome missingness, by the Para and NP estimators. Under Assumption 3, the
identifying covariate component X^id is the randomized program-assignment indicator.

The two analyses share the same bootstrap resamples, so the reference profile of Table 4
and the delta = 0 column of Table 5 agree by construction:

    profiles    all profiles at delta = 0                        (Table 4, Figure 3)
    reference   the sensitivity grid over delta at the reference  (Table 5)

    python run_njcs.py --boot-reps 500 --sens-points 41 --n-jobs 8

Writes profile_results.csv, reference_results.csv, and the manuscript outputs in ../Tab.
"""

import argparse
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

SCRIPT_DIR = Path(__file__).resolve().parent
TAB_DIR = SCRIPT_DIR.parent / "Tab"

DATA_CSV = SCRIPT_DIR / "Jobcorpdata.csv"
PROFILE_CSV = SCRIPT_DIR / "profile_results.csv"
REFERENCE_CSV = SCRIPT_DIR / "reference_results.csv"

BOOT_REPS = 500
BOOT_SEED = 20251103
SENS_POINTS = 41
SENS_RANGE = (-2.0, 2.0)
ASSUMPTIONS = ("A1", "A2", "A3")
T0, T1 = 0.0, 1.0

# Earnings are supplied as an annual figure; the manuscript reports weekly earnings.
Y_SCALE = 52.1429

# Baseline covariates: Z is the randomized program assignment, and x1 to x7 are gender, age
# group, race, parenthood, arrest history, education, and prior-year earnings.
X_COLS = ["Z"] + [f"x{k}" for k in range(1, 8)]
# Codes that stand for "missing" rather than a covariate level.
PLACEHOLDER_MISS = {"x5": 2, "x6": 4, "x7": 5}
# The identifying covariate component X^id under Assumption 3.
X_ID = "Z"

EM_MAX_ITER = 30
EM_TOL = 1e-6

# A stratum smaller than this is left unweighted rather than solved, since its 2 x 2 system
# is too sparse to be informative.
MIN_STRATUM_N = 20

# The reference profile of Section 6.2: the most common level of each covariate among the
# units with covariates and treatment observed.
REF_PROFILE = {"Z": 1, "x1": 0, "x2": 0, "x3": 1, "x4": 0, "x5": 0, "x6": 1, "x7": 0}

# Each profile modifies the reference profile in the listed characteristics only.
PROFILES = [
    ("Reference", {}),
    ("Female", {"x1": 1}),
    ("Hispanic", {"x3": 2}),
    ("Ever arrested", {"x5": 1}),
    ("Prior earnings $1k-$5k", {"x7": 2}),
    ("Age 18-19, prior earnings $1k-$5k", {"x2": 1, "x7": 2}),
    ("Female parent, age 20-24", {"x1": 1, "x2": 2, "x4": 1}),
]


# Regression

def expit(z):
    """Inverse logit, clipped for numerical stability."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def irls_logistic(X, y, offset=None, w=None, reg=1e-6, max_iter=80, tol=1e-6):
    """Weighted logistic regression by iteratively reweighted least squares. The offset
    carries the sensitivity term delta * s(.) of Section 4.4."""
    X = np.asarray(X, float)
    y = np.asarray(y, float).reshape(-1)
    n, p = X.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, float).reshape(-1)
    wt = np.ones(n) if w is None else np.asarray(w, float).reshape(-1)

    beta = np.zeros(p)
    ridge = reg * np.eye(p)
    for _ in range(max_iter):
        eta = X @ beta + off
        mu = np.clip(expit(eta), 1e-9, 1.0 - 1e-9)
        W = wt * (mu * (1.0 - mu))
        z = eta + (y - mu) / (mu * (1.0 - mu))
        beta_new = np.linalg.solve(X.T @ (X * W[:, None]) + ridge, X.T @ (W * (z - off)))
        if np.linalg.norm(beta_new - beta) <= tol * (1.0 + np.linalg.norm(beta)):
            return beta_new
        beta = beta_new
    return beta


def gamma_glm_log(X, y, reg=1e-6, max_iter=100, tol=1e-8):
    """Gamma regression with a log link, for the right-skewed positive earnings."""
    X = np.asarray(X, float)
    y = np.asarray(y, float).reshape(-1)
    XtX = X.T @ X + reg * np.eye(X.shape[1])
    beta = np.linalg.solve(XtX, X.T @ np.log(np.maximum(y, 1e-12)))
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -50.0, 50.0)
        mu = np.exp(eta)
        z = eta + (y - mu) / np.maximum(mu, 1e-12)
        beta_new = np.linalg.solve(XtX, X.T @ z)
        if np.linalg.norm(beta_new - beta) <= tol * (1.0 + np.linalg.norm(beta)):
            return beta_new
        beta = beta_new
    return beta


def design(T, W):
    """Outcome design (1, T, W(X), T * W(X))."""
    T = np.asarray(T, float).reshape(-1)
    return np.column_stack([np.ones_like(T), T, W, T[:, None] * W])


def _eval_row(w_ref, t):
    """The design row (1, t, W(x), t * W(x)) at one profile and treatment level."""
    return np.concatenate(([1.0, float(t)], w_ref, float(t) * w_ref))


def prob_at(beta, w_ref, t):
    """The fitted p(t, x) at one profile."""
    return float(expit(np.asarray(beta, float) @ _eval_row(w_ref, t)))


def mean_at(theta, w_ref, t):
    """The fitted m(t, x) at one profile."""
    return float(np.exp(np.clip(np.asarray(theta, float) @ _eval_row(w_ref, t), -50.0, 50.0)))


def cate(p0, p1, m0, m1):
    """The two-part CATE p(t1, x) m(t1, x) - p(t0, x) m(t0, x)."""
    if not all(np.isfinite([p0, p1, m0, m1])):
        return float("nan")
    return float(p1 * m1 - p0 * m0)


# Data

def prepare_data(csv_path):
    """Load the NJCS data and put it on the manuscript's scale: weekly earnings, binary
    response indicators, and covariate levels with the missing codes set to NA."""
    df = pd.read_csv(csv_path).rename(columns={"M": "T", "R_m": "R_t"})
    df["Y"] = df["Y"] / Y_SCALE
    df["R_y"] = (df["R_y"].astype(int) > 0).astype(int)
    df["R_t"] = (df["R_t"].astype(int) > 0).astype(int)
    df["T"] = (df["T"].fillna(0).to_numpy() > 0).astype(float)
    # D = I(Y > 0), observed only when the outcome is observed.
    df["D"] = np.where(df["R_y"] == 1, (df["Y"] > 0).astype(int), np.nan)
    for col in X_COLS:
        df[col] = df[col].astype("Int64")
    for col, code in PLACEHOLDER_MISS.items():
        df.loc[df[col] == code, col] = pd.NA
    df["R_x"] = df[X_COLS].notna().all(axis=1).astype(int)
    return df


def covariate_levels(df):
    """The observed levels of each covariate, taken over the units with covariates and
    treatment observed."""
    sub = df[(df["R_t"] == 1) & (df["R_x"] == 1)]
    return {c: sorted(sub[c].dropna().astype(int).unique().tolist()) for c in X_COLS}


def dummy_columns(levels):
    """Names of the covariate dummies W(X), with the first level of each covariate
    dropped as the reference."""
    return [f"{c}_{lv}" for c in X_COLS for lv in levels[c][1:]]


def build_W(frame, levels, w_cols):
    """The covariate dummies W(X) for a frame. A unit with a missing covariate gets
    zeros in those columns and never enters the estimates."""
    W = np.zeros((len(frame), len(w_cols)), float)
    index = {c: j for j, c in enumerate(w_cols)}
    for c in X_COLS:
        values = frame[c].to_numpy(dtype="float64", na_value=np.nan)
        for lv in levels[c][1:]:
            W[:, index[f"{c}_{lv}"]] = (values == float(lv)).astype(float)
    return W


def profile_W(profile, levels, w_cols):
    """The dummy row W(x) at one covariate profile."""
    frame = pd.DataFrame({c: [profile[c]] for c in X_COLS}).astype("Int64")
    return build_W(frame, levels, w_cols)[0]


def profile_codes(df, cols):
    """Integer code for each unit's covariate profile, plus the map from profile to code.
    A unit with any covariate missing gets -1 and is dropped from the profile analyses."""
    mask = df[cols].notna().all(axis=1)
    tuples = [tuple(map(int, row)) for row in df.loc[mask, list(cols)].astype(int).to_numpy()]
    codes, uniques = pd.factorize(pd.Index(tuples), sort=False)
    out = np.full(len(df), -1, int)
    out[mask.to_numpy()] = codes.astype(int)
    return out, {tuple(v): int(i) for i, v in enumerate(list(uniques))}


class Arrays:
    """Estimator inputs held as plain arrays, so a bootstrap resample is one index into
    them. Built once on the full data and reindexed by take."""

    def __init__(self, df, levels, w_cols):
        W = build_W(df, levels, w_cols)
        xc_cols = [c for c in X_COLS if c != X_ID]
        self.n = len(df)
        self.T = df["T"].to_numpy(float)
        self.W = W
        # X^c: the covariates other than the identifying component X^id.
        self.Wc = W[:, [j for j, c in enumerate(w_cols) if not c.startswith(f"{X_ID}_")]]
        self.Xy = design(self.T, W)
        self.D = df["D"].to_numpy(float)
        self.Y = df["Y"].to_numpy(float)
        self.RX = df["R_x"].to_numpy(float)
        self.RT = df["R_t"].to_numpy(float)
        self.RY = df["R_y"].to_numpy(float)
        self.Xid = df[X_ID].to_numpy(dtype="float64", na_value=np.nan)
        self.profile, self.profile_map = profile_codes(df, X_COLS)
        self.xc_profile, self.xc_map = profile_codes(df, xc_cols)

    def take(self, idx):
        """One bootstrap resample: the same arrays indexed by idx, with the profile maps
        carried over so profile codes stay comparable across resamples."""
        out = object.__new__(Arrays)
        out.n = len(idx)
        for name in ("T", "W", "Wc", "Xy", "D", "Y", "RX", "RT", "RY", "Xid",
                     "profile", "xc_profile"):
            setattr(out, name, getattr(self, name)[idx])
        out.profile_map, out.xc_map = self.profile_map, self.xc_map
        return out


# Para: the two-part parametric estimator

def fit_magnitude(A):
    """Gamma regression for m(t, x) on the complete cases with positive earnings."""
    sel = (A.RT == 1) & (A.RX == 1) & (A.RY == 1) & np.isfinite(A.Y) & (A.Y > 0)
    return gamma_glm_log(A.Xy[sel], A.Y[sel])


def fit_probability(A, dag, delta=0.0):
    """EM for p(t, x) under assumption dag, with the sensitivity offset delta
    reintroducing the excluded pathway."""
    sel = (A.RT == 1) & (A.RX == 1)
    Xy, T, W, Wc = A.Xy[sel], A.T[sel], A.W[sel], A.Wc[sel]
    d, r = A.D[sel], A.RY[sel]
    x_id = A.Xid[sel]
    obs = np.isfinite(d)
    mis = ~obs
    n_obs, n_mis = int(obs.sum()), int(mis.sum())

    # The response design V(x, t, d) keeps only the pathway the assumption allows: it drops
    # D under Assumption 1, T under Assumption 2, and X^id under Assumption 3.
    def response_design(use, d_vals):
        d_vals = np.asarray(d_vals, float).reshape(-1)
        intercept = np.ones(int(use.sum()))
        if dag == "A1":
            return np.column_stack([intercept, W[use], T[use]])
        if dag == "A2":
            return np.column_stack([intercept, W[use], d_vals])
        return np.column_stack([intercept, T[use], Wc[use], d_vals])

    def offset(use, d_vals):
        # The excluded variable is D under A1, T under A2, and X^id under A3.
        if dag == "A1":
            return delta * np.asarray(d_vals, float).reshape(-1)
        if dag == "A2":
            return delta * T[use]
        return delta * x_id[use]

    # A unit with D missing enters the M-step twice, once as D = 1 and once as D = 0, so the
    # stacked response design and offset carry both rows.
    one_mis, zero_mis = np.ones(n_mis), np.zeros(n_mis)
    V_obs = response_design(obs, d[obs])
    Z1, Z0 = response_design(mis, one_mis), response_design(mis, zero_mis)
    off_all = np.concatenate([offset(obs, d[obs]), offset(mis, one_mis), offset(mis, zero_mis)])

    beta = irls_logistic(Xy[obs], d[obs])
    phi = irls_logistic(V_obs, r[obs])

    for _ in range(EM_MAX_ITER):
        prev = np.concatenate([beta, phi])

        # E-step: the latent D is binary, so its conditional distribution given R^Y = 0 is
        # an exact two-point mixture.
        p1 = expit(Xy[mis] @ beta)
        w1 = p1 * (1.0 - expit(Z1 @ phi + offset(mis, one_mis)))
        w0 = (1.0 - p1) * (1.0 - expit(Z0 @ phi + offset(mis, zero_mis)))
        denom = np.maximum(w1 + w0, 1e-12)
        w1, w0 = w1 / denom, w0 / denom
        weights = np.concatenate([np.ones(n_obs), w1, w0])

        # M-step.
        beta = irls_logistic(np.vstack([Xy[obs], Xy[mis], Xy[mis]]),
                             np.concatenate([d[obs], one_mis, zero_mis]), w=weights)
        phi = irls_logistic(np.vstack([V_obs, Z1, Z0]),
                            np.concatenate([r[obs], r[mis], r[mis]]),
                            w=weights, offset=off_all)

        if np.linalg.norm(np.concatenate([beta, phi]) - prev) <= EM_TOL * (1.0 + np.linalg.norm(prev)):
            break
    return beta


# NP: the exact finite-support 2SLS system

def solve_response_odds(M, q):
    """Solve the exact 2 x 2 system of Section 6.2 for the response odds at D = 0 and D = 1,
    under the non-negativity constraint zeta >= 0."""
    zeta = np.linalg.lstsq(M, q, rcond=None)[0]
    if np.isfinite(zeta).all() and np.all(zeta >= -1e-10):
        return np.maximum(zeta, 0.0)
    sv = np.linalg.svd(M.T @ M, compute_uv=False)
    if not (sv[0] > 0 and sv[-1] / sv[0] > 1e-12):
        return np.maximum(np.nan_to_num(zeta), 0.0)
    return np.maximum(nnls(M, q)[0], 0.0)


def build_system(shadow, mask, RY, D):
    """The exact 2 x 2 system of Section 6.2 within one stratum. Each row is one value of the
    binary shadow variable, and the two unknowns are the response odds at D = 0 and D = 1."""
    n = int(mask.sum())
    codes = shadow[mask].astype(int)
    r, d = RY[mask], D[mask]
    ok = np.isfinite(d)
    cnt_nonresp = np.bincount(codes[r == 0], minlength=2).astype(float)
    cnt_d0 = np.bincount(codes[(r == 1) & ok & (d <= 0.5)], minlength=2).astype(float)
    cnt_d1 = np.bincount(codes[(r == 1) & ok & (d > 0.5)], minlength=2).astype(float)
    rows = np.where(cnt_nonresp + cnt_d0 + cnt_d1 > 0)[0]
    return np.column_stack([cnt_d0[rows], cnt_d1[rows]]) / n, cnt_nonresp[rows] / n


def np_probability(A, dag, ref_code, ref_xc_code):
    """The NP estimate of p(t, x) at one profile, with the Table 4 diagnostics: the
    relative residual norm and the 99th percentile of the final weights."""
    diag = {"rel_resid_norm": float("nan"), "weight_q99": float("nan")}
    keep = (A.RX == 1) & (A.RT == 1) & (A.profile >= 0)
    cc = keep & (A.RY == 1) & (A.profile == ref_code) & np.isfinite(A.D)
    d_cc = (A.D[cc] > 0.5).astype(float)
    t_cc = A.T[cc]
    if d_cc.size == 0:
        return float("nan"), float("nan"), diag

    if dag == "A1":
        # No outcome self-censoring, so the complete cases need no reweighting.
        w = np.ones(d_cc.size)
        diag["weight_q99"] = 1.0
    else:
        w = np.full(d_cc.size, np.nan)
        resids, rhs_norms = [], []
        # Under Assumption 2 the shadow is T, within the covariate profile; under
        # Assumption 3 it is X^id, within each stratum of (T, X^c).
        if dag == "A2":
            strata = [(np.ones(d_cc.size, bool), keep & (A.profile == ref_code), A.T)]
        else:
            strata = [(t_cc == t, keep & (A.xc_profile == ref_xc_code) & (A.T == t), A.Xid)
                      for t in (T0, T1)]

        for sel_cc, mask, shadow in strata:
            if (mask.sum() < MIN_STRATUM_N or sel_cc.sum() == 0
                    or np.sum(A.RY[mask] == 0) == 0):
                continue
            M, q = build_system(shadow, mask, A.RY, A.D)
            if M.shape[0] < 2:
                continue
            zeta = solve_response_odds(M, q)
            resids.append(float(np.linalg.norm(M @ zeta - q)))
            rhs_norms.append(float(np.linalg.norm(q)))
            w[sel_cc] = 1.0 + zeta[0] + d_cc[sel_cc] * (zeta[1] - zeta[0])

        if resids:
            diag["rel_resid_norm"] = (float(np.sqrt(np.sum(np.square(resids))))
                                      / max(float(np.sqrt(np.sum(np.square(rhs_norms)))), 1e-12))
        w = np.maximum(np.where(np.isfinite(w) & (w > 0), w, 1.0), 1.0)
        diag["weight_q99"] = float(np.quantile(w, 0.99))

    def weighted(t):
        sel = t_cc == t
        return float(np.sum(w[sel] * d_cc[sel]) / np.sum(w[sel])) if sel.any() else float("nan")

    return weighted(T0), weighted(T1), diag


def np_magnitude(A, ref_code):
    """The NP estimate of m(t, x): the complete-case mean of the positive earnings
    within the profile."""
    cc = ((A.RX == 1) & (A.RT == 1) & (A.RY == 1) & (A.profile == ref_code)
          & np.isfinite(A.Y) & (A.Y > 0))
    out = []
    for t in (T0, T1):
        sel = cc & (A.T == t)
        out.append(float(np.mean(A.Y[sel])) if sel.any() else float("nan"))
    return out[0], out[1]


# Fitting every estimator at every profile

def profile_lookup(A):
    """The profile code of each reported profile, in X and in X^c."""
    xc_cols = [c for c in X_COLS if c != X_ID]
    out = {}
    for label, overrides in PROFILES:
        prof = {**REF_PROFILE, **overrides}
        out[label] = (
            int(A.profile_map.get(tuple(int(prof[c]) for c in X_COLS), -1)),
            int(A.xc_map.get(tuple(int(prof[c]) for c in xc_cols), -1)),
        )
    return out


def fit_profiles(A, w_ref, codes, diagnostics=False):
    """Para and NP CATE estimates at every profile, under each assumption, at delta = 0."""
    theta = fit_magnitude(A)
    beta = {dag: fit_probability(A, dag) for dag in ASSUMPTIONS}
    out = {}
    for label, _ in PROFILES:
        w = w_ref[label]
        ref_code, ref_xc_code = codes[label]
        m0_np, m1_np = np_magnitude(A, ref_code)
        for dag in ASSUMPTIONS:
            out[("Para", label, dag)] = cate(
                prob_at(beta[dag], w, T0), prob_at(beta[dag], w, T1),
                mean_at(theta, w, T0), mean_at(theta, w, T1))
            p0, p1, diag = np_probability(A, dag, ref_code, ref_xc_code)
            out[("NP", label, dag)] = cate(p0, p1, m0_np, m1_np)
            if diagnostics:
                for k, v in diag.items():
                    out[("diag", f"{label}|{dag}", k)] = v
    return out


def fit_sensitivity(A, w_ref, grid):
    """Para CATE at the reference profile across the sensitivity grid (Section 4.4)."""
    theta = fit_magnitude(A)
    m0, m1 = mean_at(theta, w_ref, T0), mean_at(theta, w_ref, T1)
    out = {}
    for dag in ASSUMPTIONS:
        for delta in grid:
            beta = fit_probability(A, dag, float(delta))
            out[(dag, float(delta))] = cate(prob_at(beta, w_ref, T0),
                                            prob_at(beta, w_ref, T1), m0, m1)
    return out


# Bootstrap

def bootstrap_indices(n, boot_reps):
    """Bootstrap resample indices, drawn once and shared by both analyses so that the
    reference profile of Table 4 and the delta = 0 column of Table 5 agree."""
    seeds = np.random.default_rng(BOOT_SEED).integers(1, 2 ** 31 - 1, size=int(boot_reps))
    return [np.random.default_rng(int(s)).integers(0, n, size=n) for s in seeds]


def percentile_ci(values):
    """The 95% bootstrap percentile interval."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan"), float("nan")
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def run_boot(worker, boot_idx, n_jobs):
    """Refit the analysis on every bootstrap resample."""
    if n_jobs <= 1:
        return [worker(idx) for idx in boot_idx]
    with ThreadPool(processes=n_jobs) as pool:
        return list(pool.imap(worker, boot_idx, chunksize=1))


# Profile support counts

def support_counts(df):
    """Per profile and credential group: units with covariates and treatment observed,
    and how many of those have the outcome observed."""
    base = df[(df["R_t"] == 1) & (df["R_x"] == 1)]
    rows = []
    for label, overrides in PROFILES:
        prof = {**REF_PROFILE, **overrides}
        mask = np.ones(len(base), bool)
        for c, v in prof.items():
            mask &= base[c].to_numpy(dtype="float64", na_value=np.nan) == float(v)
        sub = base.loc[mask]
        rec = {"Profile": label}
        for t in (T0, T1):
            st = sub[sub["T"] == t]
            rec[f"n_T{int(t)}"] = len(st)
            rec[f"n_obs_T{int(t)}"] = int((st["R_y"] == 1).sum())
        rows.append(rec)
    return pd.DataFrame(rows).set_index("Profile")


# Tables and figure

def _fmt_est(v, lo, hi):
    """Format an estimate with its interval, as the tables report it."""
    if not all(np.isfinite([v, lo, hi])):
        return "--"
    return f"{v:.1f} [{lo:.1f}, {hi:.1f}]"


def _fmt(v, digits=3):
    """Format a number for LaTeX, with a dash where it does not apply."""
    v = float(v)
    return "--" if not np.isfinite(v) else f"{v:.{digits}f}"


def _latex(label):
    """Protect the dollar signs in a profile label."""
    return str(label).replace("$", r"\$")


def write_profile_table(prof, support):
    """Table 4: profile-specific CATE estimates in Panel A, NP diagnostics in Panel B."""
    lines = [
        "% Generated by njcs/run_njcs.py",
        r"\begingroup\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textit{Panel A. Profile-specific CATE estimates}} \\",
        r"\midrule",
        r"Profile & Est. & $T=0$ & $T=1$ & A1 & A2 & A3 \\",
        r"\midrule",
    ]
    diag_rows = []
    for label, _ in PROFILES:
        s = support.loc[label]
        for i, estimator in enumerate(("Para", "NP")):
            sub = prof[(prof["Profile"] == label) & (prof["Estimator"] == estimator)]
            cells = ([f"{int(s['n_obs_T0'])}/{int(s['n_T0'])}",
                      f"{int(s['n_obs_T1'])}/{int(s['n_T1'])}"] if i == 0 else ["", ""])
            row = [_latex(label) if i == 0 else "", estimator, *cells]
            for dag in ASSUMPTIONS:
                d = sub[sub["Assumption"] == dag]
                row.append("--" if d.empty
                           else _fmt_est(*d.iloc[0][["Estimate", "CI_lower", "CI_upper"]]))
            lines.append(" & ".join(row) + r" \\")
            if estimator == "NP":
                a2 = sub[sub["Assumption"] == "A2"].iloc[0]
                a3 = sub[sub["Assumption"] == "A3"].iloc[0]
                diag_rows.append([
                    _latex(label),
                    f"{_fmt(a2['rel_resid_norm'])}/{_fmt(a3['rel_resid_norm'])}",
                    f"{_fmt(a2['weight_q99'])}/{_fmt(a3['weight_q99'])}",
                ])
        lines.append(r"\addlinespace[1pt]")
    lines.pop()

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\multicolumn{3}{l}{\textit{Panel B. NP diagnostics, reported as A2/A3}} \\",
        r"\midrule",
        r"Profile & Rel. $\|r\|_2$ & $\omega_{.99}$ \\",
        r"\midrule",
    ]
    lines += [" & ".join(r) + r" \\" for r in diag_rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup"]
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / "jobcorp_profiles_main.tex").write_text("\n".join(lines) + "\n")
    print(f"[write] {TAB_DIR / 'jobcorp_profiles_main.tex'}")


def write_sensitivity_table(sens):
    """Table 5: the reference-profile sensitivity analysis across the delta grid."""
    lines = [
        "% Generated by njcs/run_njcs.py",
        r"\begingroup\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & $\delta=-2$ & $\delta=0$ & $\delta=2$ & Point-estimate range & "
        r"CI union (lower, upper) \\",
        r"\midrule",
    ]
    for dag in ASSUMPTIONS:
        d = sens[sens["Assumption"] == dag].sort_values("delta")
        cells = []
        for delta in (-2.0, 0.0, 2.0):
            row = d.iloc[int(np.argmin(np.abs(d["delta"].to_numpy(float) - delta)))]
            cells.append(_fmt_est(row["Estimate"], row["CI_lower"], row["CI_upper"]))
        est, lo, hi = d["Estimate"], d["CI_lower"], d["CI_upper"]
        lines.append(
            f"{dag} sensitivity & {cells[0]} & {cells[1]} & {cells[2]} & "
            f"[{est.min():.1f}, {est.max():.1f}] & [{lo.min():.1f}, {hi.max():.1f}] " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup"]
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / "njcs_sensitivity_summary_table.tex").write_text("\n".join(lines) + "\n")
    print(f"[write] {TAB_DIR / 'njcs_sensitivity_summary_table.tex'}")


def write_forest_plot(prof):
    """Figure 3: the profile forest plot of the Para and NP estimates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [label for label, _ in PROFILES]
    offsets = {("Para", "A1"): -0.27, ("Para", "A2"): -0.16, ("Para", "A3"): -0.05,
               ("NP", "A1"): 0.08, ("NP", "A2"): 0.19, ("NP", "A3"): 0.30}
    markers = {"Para": "o", "NP": "s"}

    fig, ax = plt.subplots(figsize=(9.2, max(5.0, 0.58 * len(labels) + 2.0)))
    for estimator in ("Para", "NP"):
        for dag in ASSUMPTIONS:
            sub = prof[(prof["Estimator"] == estimator) & (prof["Assumption"] == dag)]
            xs, ys, lo, hi = [], [], [], []
            for i, label in enumerate(labels):
                est, a, b = sub[sub["Profile"] == label].iloc[0][
                    ["Estimate", "CI_lower", "CI_upper"]]
                if not all(np.isfinite([est, a, b])):
                    continue
                xs.append(est)
                ys.append(i + offsets[(estimator, dag)])
                lo.append(max(est - min(a, b), 0.0))
                hi.append(max(max(a, b) - est, 0.0))
            ax.errorbar(xs, ys, xerr=[lo, hi], fmt=markers[estimator], capsize=2.5,
                        markersize=3.5, linewidth=0.9, label=f"{estimator} {dag}")

    ax.axvline(0.0, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([lab.replace("$", r"\$") for lab in labels])
    ax.invert_yaxis()
    ax.margins(y=0.03)
    ax.set_xlabel("Estimated CATE in weekly earnings")
    ax.set_ylabel("Profile")
    # Reorder so the legend reads Para across the top row and NP below it, assumption by
    # assumption, as in Figure 3.
    handles, legend_labels = ax.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]
    ax.legend([handles[i] for i in order], [legend_labels[i] for i in order],
              loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize="small",
              frameon=True, columnspacing=1.4, handletextpad=0.4)
    fig.tight_layout()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TAB_DIR / "jobcorp_profiles_forest.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {TAB_DIR / 'jobcorp_profiles_forest.pdf'}")


def main():
    """Run both NJCS analyses and write the tables and the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot-reps", type=int, default=BOOT_REPS)
    parser.add_argument("--sens-points", type=int, default=SENS_POINTS)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--tables-only", action="store_true",
                        help="rebuild the tables and figure from the stored result CSVs")
    args = parser.parse_args()

    df = prepare_data(DATA_CSV)
    if args.tables_only:
        prof = pd.read_csv(PROFILE_CSV)
        write_profile_table(prof, support_counts(df))
        write_forest_plot(prof)
        write_sensitivity_table(pd.read_csv(REFERENCE_CSV))
        return

    levels = covariate_levels(df)
    w_cols = dummy_columns(levels)
    A = Arrays(df, levels, w_cols)
    codes = profile_lookup(A)
    w_ref = {label: profile_W({**REF_PROFILE, **ov}, levels, w_cols) for label, ov in PROFILES}
    boot_idx = bootstrap_indices(A.n, args.boot_reps)
    grid = np.linspace(*SENS_RANGE, int(args.sens_points))

    print(f"[run] NJCS: n={A.n}, profiles={len(PROFILES)}, boot={args.boot_reps}, "
          f"jobs={args.n_jobs}", flush=True)

    # Table 4 and Figure 3: every profile at delta = 0.
    point = fit_profiles(A, w_ref, codes, diagnostics=True)
    boot = run_boot(lambda idx: fit_profiles(A.take(idx), w_ref, codes), boot_idx, args.n_jobs)
    rows = []
    for label, _ in PROFILES:
        for estimator in ("Para", "NP"):
            for dag in ASSUMPTIONS:
                key = (estimator, label, dag)
                lo, hi = percentile_ci(np.array([b[key] for b in boot]))
                rows.append({
                    "Profile": label, "Estimator": estimator, "Assumption": dag,
                    "Estimate": point[key], "CI_lower": lo, "CI_upper": hi,
                    "rel_resid_norm": point.get(("diag", f"{label}|{dag}", "rel_resid_norm"), np.nan),
                    "weight_q99": point.get(("diag", f"{label}|{dag}", "weight_q99"), np.nan),
                })
    prof = pd.DataFrame(rows)
    prof.to_csv(PROFILE_CSV, index=False)
    print(f"[write] {PROFILE_CSV}")
    write_profile_table(prof, support_counts(df))
    write_forest_plot(prof)

    # Table 5: the sensitivity grid at the reference profile.
    ref_w = w_ref["Reference"]
    point_s = fit_sensitivity(A, ref_w, grid)
    boot_s = run_boot(lambda idx: fit_sensitivity(A.take(idx), ref_w, grid), boot_idx, args.n_jobs)
    rows = []
    for dag in ASSUMPTIONS:
        for delta in grid:
            key = (dag, float(delta))
            lo, hi = percentile_ci(np.array([b[key] for b in boot_s]))
            rows.append({"Assumption": dag, "delta": float(delta),
                         "Estimate": point_s[key], "CI_lower": lo, "CI_upper": hi})
    sens = pd.DataFrame(rows)
    sens.to_csv(REFERENCE_CSV, index=False)
    print(f"[write] {REFERENCE_CSV}")
    write_sensitivity_table(sens)


if __name__ == "__main__":
    main()
