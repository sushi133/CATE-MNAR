"""National Job Corps Study analysis (Section 6, Figures 4 and 5).

    python run_njcs.py --boot-reps 500 --sens-points 41 --n-jobs 8
    python run_njcs.py --figures-only    # Figures 4 and 5 from the stored results
"""

import argparse
import multiprocessing as mp
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation" / "code"))
import exact_inference as xi  # noqa: E402
import parametric as par  # noqa: E402
from dgp import expit  # noqa: E402
from figstyle import BLUE, GRID, INK, MUTED, ORANGE, TAB_DIR, pyplot, save  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_CSV = SCRIPT_DIR / "Jobcorpdata.csv"
PROFILE_CSV = SCRIPT_DIR / "profile_results.csv"
REFERENCE_CSV = SCRIPT_DIR / "reference_results.csv"

BOOT_REPS = 500
BOOT_SEED = 20251103
SENS_POINTS = 41
SENS_RANGE = (-2.0, 2.0)
ASSUMPTIONS = ("A1", "A2", "A3")
T0, T1 = 0.0, 1.0

# Annual to weekly earnings
Y_SCALE = 52.1429

# Z: program assignment; x1-x7: gender, age group, race, parenthood, arrest history,
# education, prior earnings
X_COLS = ["Z"] + [f"x{k}" for k in range(1, 8)]
PLACEHOLDER_MISS = {"x5": 2, "x6": 4, "x7": 5}   # missing-value codes
X_ID = "Z"                                       # X^id under Assumption 3

# A Para fit is on the boundary when |response coefficient on D| exceeds this.
BOUNDARY_COEF = 10.0

# NP systems with fewer units are left unweighted.
MIN_STRATUM_N = 20

# Reference profile (Section 6.2)
REF_PROFILE = {"Z": 1, "x1": 0, "x2": 0, "x3": 1, "x4": 0, "x5": 0, "x6": 1, "x7": 0}

# Profiles: changes to the reference profile
PROFILES = [
    ("Reference", {}),
    ("Female", {"x1": 1}),
    ("Hispanic", {"x3": 2}),
    ("Ever arrested", {"x5": 1}),
    ("Prior earnings $1k-$5k", {"x7": 2}),
    ("Age 18-19, prior earnings $1k-$5k", {"x2": 1, "x7": 2}),
    ("Female parent, age 20-24", {"x1": 1, "x2": 2, "x4": 1}),
]


# Two-part model

def gamma_glm_log(X, y, reg=1e-6, max_iter=100, tol=1e-8):
    """Gamma regression with a log link."""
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
    """Load the data: weekly earnings, binary response indicators, missing codes set to NA."""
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
    """Observed levels of each covariate among the units with X and T observed."""
    sub = df[(df["R_t"] == 1) & (df["R_x"] == 1)]
    return {c: sorted(sub[c].dropna().astype(int).unique().tolist()) for c in X_COLS}


def dummy_columns(levels):
    """Names of the covariate dummies W(X), with the first level of each covariate as reference."""
    return [f"{c}_{lv}" for c in X_COLS for lv in levels[c][1:]]


def build_W(frame, levels, w_cols):
    """Covariate dummies W(X); a missing covariate gives zeros."""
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
    """Profile code of each unit (-1 if a covariate is missing), and the code map."""
    mask = df[cols].notna().all(axis=1)
    tuples = [tuple(map(int, row)) for row in df.loc[mask, list(cols)].astype(int).to_numpy()]
    codes, uniques = pd.factorize(pd.Index(tuples), sort=False)
    out = np.full(len(df), -1, int)
    out[mask.to_numpy()] = codes.astype(int)
    return out, {tuple(v): int(i) for i, v in enumerate(list(uniques))}


class Arrays:
    """Estimator inputs as arrays, reindexed for each bootstrap resample."""

    def __init__(self, df, levels, w_cols):
        W = build_W(df, levels, w_cols)
        xc_cols = [c for c in X_COLS if c != X_ID]
        self.n = len(df)
        self.T = df["T"].to_numpy(float)
        self.W = W
        self.w_cols = list(w_cols)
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
        """One bootstrap resample of the arrays."""
        out = object.__new__(Arrays)
        out.n = len(idx)
        for name in ("T", "W", "Wc", "Xy", "D", "Y", "RX", "RT", "RY", "Xid",
                     "profile", "xc_profile"):
            setattr(out, name, getattr(self, name)[idx])
        out.profile_map, out.xc_map = self.profile_map, self.xc_map
        out.w_cols = self.w_cols
        return out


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


# Para

def fit_magnitude(A):
    """Gamma regression for m(t, x) on the complete cases with positive earnings."""
    sel = (A.RT == 1) & (A.RX == 1) & (A.RY == 1) & np.isfinite(A.Y) & (A.Y > 0)
    return gamma_glm_log(A.Xy[sel], A.Y[sel])


def fit_probability(A, dag, delta=0.0):
    """Para for p(t, x) with the sensitivity offset delta * s (Section 4.4): the coefficients,
    whether the fit is on the boundary, and the log-likelihood."""
    sel = (A.RT == 1) & (A.RX == 1)
    Xy, T, W, Wc, x_id, d = A.Xy[sel], A.T[sel], A.W[sel], A.Wc[sel], A.Xid[sel], A.D[sel]
    obs = np.isfinite(d)
    mis = ~obs
    if dag == "A1" and abs(delta) < 1e-12:
        return par.wlogit_fit(Xy[obs], d[obs]), False, float("nan")

    def response_design(use, dv):
        one = np.ones(int(use.sum()))
        if dag == "A1":
            return np.column_stack([one, W[use], T[use]])
        if dag == "A2":
            return np.column_stack([one, W[use], dv])
        return np.column_stack([one, T[use], Wc[use], dv])

    def offset(use, dv):
        return delta * (dv if dag == "A1" else T[use] if dag == "A2" else x_id[use])

    n_mis = int(mis.sum())
    one, zero = np.ones(n_mis), np.zeros(n_mis)
    beta, phi, loglik = par.binary_selection_mle(
        Xy[obs], d[obs], Xy[mis], response_design(obs, d[obs]), response_design(mis, one),
        response_design(mis, zero), off_o=offset(obs, d[obs]), off1=offset(mis, one),
        off0=offset(mis, zero), y_col=None if dag == "A1" else -1)
    return beta, bool(dag != "A1" and abs(phi[-1]) > BOUNDARY_COEF), loglik


def para_estimates(A, w_ref, grid):
    """Para CATE at every profile (delta = 0) and at the reference profile over the delta grid."""
    theta = fit_magnitude(A)
    m = {label: (mean_at(theta, w, T0), mean_at(theta, w, T1)) for label, w in w_ref.items()}
    prof, sens, boundary, loglik = {}, {}, {}, {}
    for dag in ASSUMPTIONS:
        for delta in grid:
            beta, on_bound, ll = fit_probability(A, dag, delta)
            p = {label: (prob_at(beta, w, T0), prob_at(beta, w, T1)) for label, w in w_ref.items()}
            if abs(delta) < 1e-12:
                for label in w_ref:
                    prof[(label, dag)] = cate(*p[label], *m[label])
            sens[(dag, float(delta))] = cate(*p["Reference"], *m["Reference"])
            boundary[(dag, float(delta))] = on_bound
            loglik[(dag, float(delta))] = ll
    return prof, sens, boundary, loglik


# NP

def _np_strata(A, dag, ref_code, ref_xc_code):
    """Exact 2 x 2 systems used at one profile, as {key: (shadow, R^Y, D)}."""
    keep = (A.RX == 1) & (A.RT == 1) & (A.profile >= 0)
    if dag == "A2":
        mask = keep & (A.profile == ref_code)
        return {"profile": (A.T[mask], A.RY[mask], A.D[mask])}
    strata = {}
    for t in (T0, T1):
        mask = keep & (A.xc_profile == ref_xc_code) & (A.T == t)
        strata[t] = (A.Xid[mask], A.RY[mask], A.D[mask])
    return strata


def np_probability(A, dag, ref_code, ref_xc_code):
    """NP for p(t, x) at one profile, with the counts of systems solved and on the boundary."""
    keep = (A.RX == 1) & (A.RT == 1) & (A.profile >= 0)
    cc = keep & (A.RY == 1) & (A.profile == ref_code) & np.isfinite(A.D)
    d_cc, t_cc = (A.D[cc] > 0.5), A.T[cc]
    w = np.ones(d_cc.size)
    n_sys = n_bnd = 0
    if dag != "A1":
        strata = _np_strata(A, dag, ref_code, ref_xc_code)
        for key, (shadow, r, d) in strata.items():
            sel = np.ones(d_cc.size, bool) if dag == "A2" else (t_cc == key)
            if (r.size < MIN_STRATUM_N or not sel.any() or np.sum(r == 0) == 0
                    or np.unique(shadow).size < 2):
                continue
            zeta, on_bound = xi.exact_odds(shadow, r, d)
            n_sys, n_bnd = n_sys + 1, n_bnd + int(on_bound)
            w[sel] = 1.0 + np.where(d_cc[sel], zeta[1], zeta[0])

    def share(t):
        s = t_cc == t
        return float(np.sum(w[s] * d_cc[s]) / np.sum(w[s])) if s.any() else float("nan")

    return share(T0), share(T1), n_sys, n_bnd


def np_magnitude(A, ref_code):
    """NP for m(t, x): the complete-case mean of the positive earnings in the profile."""
    cc = ((A.RX == 1) & (A.RT == 1) & (A.RY == 1) & (A.profile == ref_code)
          & np.isfinite(A.Y) & (A.Y > 0))
    out = []
    for t in (T0, T1):
        sel = cc & (A.T == t)
        out.append(float(np.mean(A.Y[sel])) if sel.any() else float("nan"))
    return out[0], out[1]


def np_estimates(A, codes):
    """NP CATE at every profile under every assumption."""
    est, systems = {}, {}
    for label, _ in PROFILES:
        ref_code, ref_xc = codes[label]
        m0, m1 = np_magnitude(A, ref_code)
        for dag in ASSUMPTIONS:
            p0, p1, n_sys, n_bnd = np_probability(A, dag, ref_code, ref_xc)
            est[(label, dag)] = cate(p0, p1, m0, m1)
            systems[(label, dag)] = (n_sys, n_bnd)
    return est, systems


# Bootstrap

def bootstrap_indices(n, boot_reps):
    """Bootstrap resample indices, shared by both analyses."""
    seeds = np.random.default_rng(BOOT_SEED).integers(1, 2 ** 31 - 1, size=int(boot_reps))
    return [np.random.default_rng(int(s)).integers(0, n, size=n) for s in seeds]


def percentile_ci(values):
    """The 95% bootstrap percentile interval."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan"), float("nan")
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


_WORKER = None


def _call_worker(idx):
    return _WORKER(idx)


def run_boot(worker, boot_idx, n_jobs):
    """Refit on every bootstrap resample, in parallel."""
    if n_jobs <= 1:
        return [worker(idx) for idx in boot_idx]
    global _WORKER
    _WORKER = worker
    with mp.get_context("fork").Pool(processes=n_jobs) as pool:
        return list(pool.imap(_call_worker, boot_idx, chunksize=1))


# Completeness conditions (Section 6.1)

def mantel_haenszel(frame, strata, z):
    """Mantel-Haenszel odds ratio of D and the binary z across strata, its 95% interval
    (Robins, Breslow and Greenland, 1986), and the Cochran-Mantel-Haenszel statistic."""
    num = var = r = s = pr = ps_qr = qs = 0.0
    for _, g in frame.groupby(strata):
        d, v, n = g["D"].to_numpy(), g[z].to_numpy(), len(g)
        a, b = np.sum((d == 1) & (v == 1)), np.sum((d == 1) & (v == 0))
        c, e = np.sum((d == 0) & (v == 1)), np.sum((d == 0) & (v == 0))
        if min(a + b, c + e, a + c, b + e) == 0:
            continue
        num += a - (a + b) * (a + c) / n
        var += (a + b) * (c + e) * (a + c) * (b + e) / (n ** 2 * (n - 1))
        rk, sk, pk, qk = a * e / n, b * c / n, (a + e) / n, (b + c) / n
        r, s = r + rk, s + sk
        pr, ps_qr, qs = pr + pk * rk, ps_qr + pk * sk + qk * rk, qs + qk * sk
    odds = r / s
    se = np.sqrt(pr / (2 * r ** 2) + ps_qr / (2 * r * s) + qs / (2 * s ** 2))
    return odds, odds * np.exp(-1.96 * se), odds * np.exp(1.96 * se), num ** 2 / var


def completeness_tests(df):
    """D against the shadow variable among the complete cases: T given X (Assumption 2), and
    X^id given X^c in each credential group (Assumption 3)."""
    cc = df[(df["R_x"] == 1) & (df["R_t"] == 1) & (df["R_y"] == 1)]
    o, lo, hi, x2 = mantel_haenszel(cc, X_COLS, "T")
    lines = [f"completeness A2, D and T given X: odds ratio {o:.2f} [{lo:.2f}, {hi:.2f}], "
             f"chi2_1 {x2:.1f}, p {chi2.sf(x2, 1):.1e}"]
    xc = [col for col in X_COLS if col != X_ID]
    total = 0.0
    for t in (0, 1):
        o, lo, hi, x2 = mantel_haenszel(cc[cc["T"] == t], xc, X_ID)
        total += x2
        lines.append(f"completeness A3, D and X^id given X^c, T={t}: odds ratio {o:.2f} "
                     f"[{lo:.2f}, {hi:.2f}], chi2_1 {x2:.2f}, p {chi2.sf(x2, 1):.3f}")
    lines.append(f"completeness A3, both credential groups: chi2_2 {total:.1f}, "
                 f"p {chi2.sf(total, 2):.3f}")
    return lines


# Figures and numbers

def support_counts(df):
    """Units with X and T observed, and those with Y observed, by profile and credential group."""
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


def _plain(label):
    return re.sub(r"(?<=[0-9k])-(?=[0-9$])", "\u2013", str(label)).replace("$", r"\$")


# Horizontal axis of Figure 4, in dollars per week.
FOREST_LIMITS = (-250.0, 400.0)

COLOR = {"Para": ORANGE, "NP": BLUE}
BAND = {"Para": "#fad9cc", "NP": "#cde2fb"}


def write_sensitivity_figure(sens):
    """Figure 5: Para at the reference profile over the sensitivity grid."""
    plt = pyplot()
    line, band = COLOR["Para"], BAND["Para"]
    titles = {"A1": r"Assumption 1: $+\delta D$", "A2": r"Assumption 2: $+\delta T$",
              "A3": r"Assumption 3: $+\delta X^{\mathrm{id}}$"}
    hi = float(np.nanmax(sens["CI_upper"]))
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.5), sharey=True)
    for ax, dag in zip(axes, ASSUMPTIONS):
        d = sens[sens["Assumption"] == dag].sort_values("delta")
        x = d["delta"].to_numpy(float)
        ax.fill_between(x, d["CI_lower"], d["CI_upper"], color=band, lw=0, zorder=1,
                        label="95% bootstrap interval")
        ax.plot(x, d["Estimate"], color=line, lw=2, zorder=3, label="Para estimate")
        base = d.iloc[int(np.argmin(np.abs(x)))]
        ax.plot([base["delta"]], [base["Estimate"]], "o", ms=5, color=line, mec="white",
                mew=1.2, zorder=4)
        ax.axhline(0.0, color=MUTED, lw=0.8, zorder=2)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(titles[dag], color=INK)
        ax.set_xlim(x.min(), x.max())
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_xlabel(r"$\delta$", color=INK)
    axes[0].set_ylim(-0.08 * hi, 1.08 * hi)
    axes[0].set_ylabel(r"CATE in weekly earnings (\$)", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    handles, labels = handles[::-1], labels[::-1]
    fig.legend(handles, labels, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    save(fig, "njcs_sensitivity.pdf")


def write_forest_plot(prof):
    """Figure 4: estimates and 95% intervals by profile."""
    plt = pyplot(yticks=False)
    from matplotlib.lines import Line2D
    labels = [label for label, _ in PROFILES]
    offset = {"A1": -0.24, "A2": 0.0, "A3": 0.24}
    marker = {"A1": "o", "A2": "s", "A3": "D"}
    size = {"A1": 4.2, "A2": 3.8, "A3": 3.6}
    # NP intervals beyond the axis limits are truncated with an arrowhead.
    lo_all, hi_all = FOREST_LIMITS

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.4), sharey=True)
    for ax, estimator in zip(axes, ("Para", "NP")):
        color = COLOR[estimator]
        for i in range(len(labels)):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f4f3ef", lw=0, zorder=0)
        ax.axvline(0.0, color=MUTED, lw=0.8, zorder=1)
        for dag in ASSUMPTIONS:
            sub = prof[(prof["Estimator"] == estimator) & (prof["Assumption"] == dag)]
            for i, label in enumerate(labels):
                r = sub[sub["Profile"] == label]
                if r.empty:
                    continue
                est, a, b = r.iloc[0][["Estimate", "CI_lower", "CI_upper"]]
                if not all(np.isfinite([est, a, b])):
                    continue
                y = i + offset[dag]
                ax.plot([max(a, lo_all), min(b, hi_all)], [y, y], color=color, lw=1.1,
                        solid_capstyle="butt", zorder=2)
                for edge, side, mk in ((lo_all, a < lo_all, "<"), (hi_all, b > hi_all, ">")):
                    if side:
                        ax.plot([edge], [y], marker=mk, ms=3.6, color=color, mew=0,
                                zorder=3, ls="none", clip_on=False)
                ax.plot([est], [y], marker=marker[dag], ms=size[dag], color=color,
                        mec="white", mew=0.6, zorder=3, ls="none")
        ax.set_title(estimator, color=INK)
        ax.set_xlim(lo_all, hi_all)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel(r"CATE in weekly earnings (\$)", color=INK)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels([_plain(lab) for lab in labels], color=INK)
    keys = [Line2D([0], [0], color=MUTED, lw=1.1, marker=marker[d], ms=size[d], mec="white",
                   mew=0.6, label=f"Assumption {d[1]}") for d in ASSUMPTIONS]
    fig.legend(handles=keys, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.6, 1.0), handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.2)
    save(fig, "jobcorp_profiles_forest.pdf")


def text_numbers(df, prof, sens, support):
    """Numbers quoted in Section 6, written to Tab/njcs_text_numbers.txt."""
    lines = [f"applicants: {len(df)}"]
    for col, name in (("x6", "education"), ("x7", "prior earnings"), ("x5", "arrest history")):
        lines.append(f"missing {name}: {100 * df[col].isna().mean():.2f}%")
    lines.append(f"missing treatment: {100 * (df['R_t'] == 0).mean():.1f}%, missing outcome: "
                 f"{100 * (df['R_y'] == 0).mean():.1f}%")
    lines += completeness_tests(df)
    cc = df[(df["R_x"] == 1) & (df["R_t"] == 1) & (df["R_y"] == 1)]
    lines.append(f"zero earnings among the {len(cc)} complete cases: "
                 f"{100 * (cc['Y'] == 0).mean():.1f}%")
    for label, s in support.iterrows():
        lines.append(f"observed outcome / observed covariates and treatment, {label}: "
                     f"T=0 {int(s['n_obs_T0'])}/{int(s['n_T0'])}, "
                     f"T=1 {int(s['n_obs_T1'])}/{int(s['n_T1'])}")
    para, npe = prof[prof["Estimator"] == "Para"], prof[prof["Estimator"] == "NP"]
    for est, sub in (("Para", para), ("NP", npe)):
        for _, r in sub[sub["Profile"] == "Reference"].iterrows():
            lines.append(f"{est} reference {r['Assumption']}: {r['Estimate']:.1f} "
                         f"[{r['CI_lower']:.1f}, {r['CI_upper']:.1f}] ({r['Interval']})")
    lines.append(f"Para estimates positive at every profile and assumption: "
                 f"{bool((para['Estimate'] > 0).all())}")
    inc = para[para["CI_lower"] <= 0]
    lines.append(f"Para intervals that include zero: {len(inc)} of {len(para)} "
                 f"({', '.join(r['Profile'] + ' ' + r['Assumption'] for _, r in inc.iterrows())})")
    mean_by = para.groupby("Profile")["Estimate"].mean().sort_values()
    lines.append(f"Para profile with the smallest / largest estimates: {mean_by.index[0]} / "
                 f"{mean_by.index[-1]}")
    for _, r in para[para["Profile"].isin([mean_by.index[0], mean_by.index[-1]])].iterrows():
        lines.append(f"  {r['Profile']} {r['Assumption']}: {r['Estimate']:.1f} "
                     f"[{r['CI_lower']:.1f}, {r['CI_upper']:.1f}]")
    inc = npe[(npe["CI_lower"] <= 0) & (npe["CI_upper"] >= 0)]
    by = ", ".join(f"{dag} {int((inc['Assumption'] == dag).sum())}" for dag in ASSUMPTIONS)
    lines.append(f"NP intervals that include zero: {len(inc)} of {len(npe)} (by assumption: "
                 f"{by})")
    both = pd.merge(npe, para, on=["Profile", "Assumption"], suffixes=("_np", "_para"))
    overlap = ((both["CI_lower_np"] <= both["CI_upper_para"])
               & (both["CI_lower_para"] <= both["CI_upper_np"]))
    lines.append(f"NP intervals that overlap the Para interval: {int(overlap.sum())} of "
                 f"{len(both)}")
    rob = npe[npe["Assumption"] != "A1"]
    lines.append(f"NP exact systems: {int(rob['n_systems'].sum())}, on the boundary: "
                 f"{int(rob['n_boundary'].sum())}")
    for dag in ASSUMPTIONS:
        d = sens[sens["Assumption"] == dag].sort_values("delta")
        inside, bnd = d[d["boundary"] == 0], d[d["boundary"] == 1]
        inner = inside["delta"]
        line = (f"sensitivity {dag}: estimates {d['Estimate'].min():.1f}-"
                f"{d['Estimate'].max():.1f}, smallest lower endpoint {d['CI_lower'].min():.1f}, "
                f"interior for delta in [{inner.min():.1f}, {inner.max():.1f}]")
        if len(bnd):
            line += (f" with estimates {inside['Estimate'].min():.1f}-"
                     f"{inside['Estimate'].max():.1f}")
            values = sorted(set(np.round(bnd["Estimate"], 1)))
            line += "; boundary estimates " + ", ".join(f"{v:.1f}" for v in values)
        lines.append(line)
        z = d.iloc[int(np.argmin(np.abs(d["delta"].to_numpy())))]
        lines.append(f"  delta = 0: {z['Estimate']:.1f} [{z['CI_lower']:.1f}, "
                     f"{z['CI_upper']:.1f}] (bootstrap)")
        if len(bnd):
            drop = z["loglik"] - bnd["loglik"].max()
            lines.append(f"  boundary fits: log-likelihood at least {drop:.1f} below delta = 0")
    lines.append(f"sensitivity, all assumptions: estimates {sens['Estimate'].min():.1f}-"
                 f"{sens['Estimate'].max():.1f}, smallest lower endpoint "
                 f"{sens['CI_lower'].min():.1f}")
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / "njcs_text_numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[write] {TAB_DIR / 'njcs_text_numbers.txt'}")


def write_outputs(df, prof, sens, support):
    """Figures 4 and 5, and the numbers quoted in the text."""
    write_forest_plot(prof)
    write_sensitivity_figure(sens)
    text_numbers(df, prof, sens, support)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot-reps", type=int, default=BOOT_REPS)
    parser.add_argument("--sens-points", type=int, default=SENS_POINTS)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--figures-only", action="store_true",
                        help="rebuild the figures and the text numbers from the stored CSV files")
    args = parser.parse_args()

    df = prepare_data(DATA_CSV)
    levels = covariate_levels(df)
    w_cols = dummy_columns(levels)
    A = Arrays(df, levels, w_cols)
    codes = profile_lookup(A)
    w_ref = {label: profile_W({**REF_PROFILE, **ov}, levels, w_cols) for label, ov in PROFILES}
    support = support_counts(df)
    if args.figures_only:
        write_outputs(df, pd.read_csv(PROFILE_CSV), pd.read_csv(REFERENCE_CSV), support)
        return

    grid = np.union1d(np.linspace(*SENS_RANGE, int(args.sens_points)), [0.0])
    boot_idx = bootstrap_indices(A.n, args.boot_reps)
    print(f"[run] NJCS: n={A.n}, {len(PROFILES)} profiles, {grid.size} values of delta, "
          f"{args.boot_reps} bootstrap resamples, {args.n_jobs} jobs", flush=True)
    para_prof, para_sens, para_bound, para_ll = para_estimates(A, w_ref, grid)
    np_est, np_sys = np_estimates(A, codes)

    def refit(idx):
        """Para (all profiles, and the sensitivity grid) and NP on one resample."""
        B = A.take(idx)
        return (*para_estimates(B, w_ref, grid)[:2], np_estimates(B, codes)[0])

    boot = run_boot(refit, boot_idx, args.n_jobs)

    rows = []
    for label, _ in PROFILES:
        for dag in ASSUMPTIONS:
            lo, hi = percentile_ci([b[0][(label, dag)] for b in boot])
            rows.append({"Profile": label, "Estimator": "Para", "Assumption": dag,
                         "Estimate": para_prof[(label, dag)], "CI_lower": lo, "CI_upper": hi,
                         "Interval": "bootstrap", "n_systems": np.nan, "n_boundary": np.nan})
            lo, hi = percentile_ci([b[2][(label, dag)] for b in boot])
            n_sys, n_bnd = np_sys[(label, dag)]
            rows.append({"Profile": label, "Estimator": "NP", "Assumption": dag,
                         "Estimate": np_est[(label, dag)], "CI_lower": lo, "CI_upper": hi,
                         "Interval": "bootstrap", "n_systems": n_sys, "n_boundary": n_bnd})
    prof = pd.DataFrame(rows)
    prof.to_csv(PROFILE_CSV, index=False)
    print(f"[write] {PROFILE_CSV}")

    sens = pd.DataFrame([
        {"Assumption": dag, "delta": float(delta), "Estimate": para_sens[(dag, float(delta))],
         **dict(zip(("CI_lower", "CI_upper"),
                    percentile_ci([b[1][(dag, float(delta))] for b in boot]))),
         "boundary": int(para_bound[(dag, float(delta))]),
         "loglik": para_ll[(dag, float(delta))]}
        for dag in ASSUMPTIONS for delta in grid])
    sens.to_csv(REFERENCE_CSV, index=False)
    print(f"[write] {REFERENCE_CSV}")
    write_outputs(df, prof, sens, support)


if __name__ == "__main__":
    main()
