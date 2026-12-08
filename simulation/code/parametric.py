"""The estimators other than NP (Section 5.1): Oracle, CCA, MI, Para and Para (full)."""

import math

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy import stats
from scipy.optimize import minimize

from dgp import T0, T1, expit

RIDGE = 1e-6               # ridge on every logistic coefficient vector
QUAD_POINTS = 12           # Gauss-Hermite points
MI_IMPUTATIONS = 5
MI_CYCLES = 10             # data-augmentation sweeps per imputation
MI_MAX_TRIES = 50          # rejection-sampling rounds per draw
RESPONSE_STARTS = (-3.0, 0.0, 3.0)   # starting values of the response coefficient on Y
MLE_MAX_ITER = 5000
MLE_GTOL = 1e-7
FULL_MAXCOR = 50           # optimizer setting for Para (full), which has many parameters


# Regression fits and the CATE

def wlogit_fit(X, y, w=None, reg=RIDGE, max_iter=60, tol=1e-6):
    """Weighted logistic regression by iteratively reweighted least squares."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    beta = np.zeros(p)
    w_case = np.ones(n) if w is None else np.asarray(w, float)
    ridge = reg * np.eye(p)
    for _ in range(max_iter):
        eta = X @ beta
        p_hat = np.clip(expit(eta), 1e-9, 1.0 - 1e-9)
        W = w_case * (p_hat * (1.0 - p_hat))
        z = eta + (y - p_hat) / (p_hat * (1.0 - p_hat))
        beta_new = np.linalg.solve(X.T @ (X * W[:, None]) + ridge, X.T @ (W * z))
        if np.linalg.norm(beta_new - beta) <= tol * (1.0 + np.linalg.norm(beta)):
            return beta_new
        beta = beta_new
    return beta


def wols_fit(X, y, w=None, ridge=1e-10):
    """Weighted least squares with a small ridge."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if w is None:
        XtWX, XtWy = X.T @ X, X.T @ y
    else:
        w = np.asarray(w, float)
        XtWX, XtWy = X.T @ (X * w[:, None]), X.T @ (y * w)
    return np.linalg.solve(XtWX + ridge * np.eye(X.shape[1]), XtWy)


def w_resid_var(X, y, beta, w=None, ddof=0):
    """Weighted residual variance of a fitted linear model."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    r2 = (y - X @ np.asarray(beta, float)) ** 2
    ww = np.ones_like(y) if w is None else np.asarray(w, float)
    sw = float(max(ww.sum(), 1e-12))
    denom = max(sw - ddof, 1.0) if ddof else sw
    return float((ww * r2).sum() / denom)


def design_Y(T, X):
    """Outcome design (1, T, X, T*X)."""
    T = np.asarray(T, float)
    X = np.asarray(X, float)
    return np.column_stack([np.ones_like(T), T, X, T * X])


def design_RY(dag, T, X, Y):
    """Outcome-response design: (X, T) under A1, (X, Y) under A2, (T, Y) under A3."""
    one = np.ones_like(T, float)
    if dag == "A1":
        return np.column_stack([one, X, T])
    if dag == "A2":
        return np.column_stack([one, X, Y])
    return np.column_stack([one, T, Y])


def cate_from_beta(ytype, beta, x):
    """CATE at covariate value x implied by outcome coefficients beta."""
    b0, bt, bx, btx = map(float, np.asarray(beta, float)[:4])
    if ytype == "bin":
        def p(t):
            return float(expit(b0 + bt * t + bx * x + btx * t * x))
        return p(T1) - p(T0)
    return (T1 - T0) * (bt + btx * x)


# Wald and Rubin intervals (Section 5.1)

def coef_cov(ytype, X, y, beta):
    """Model-based covariance of the outcome coefficients."""
    X = np.asarray(X, float)
    beta = np.asarray(beta, float)
    if ytype == "bin":
        p = expit(X @ beta)
        return np.linalg.inv(X.T @ (X * (p * (1.0 - p))[:, None]))
    r = np.asarray(y, float) - X @ beta
    s2 = float(r @ r) / max(len(r) - X.shape[1], 1)
    return s2 * np.linalg.inv(X.T @ X)


def cate_grad(ytype, beta, x):
    """Gradient of cate_from_beta with respect to beta, for the delta method."""
    if ytype == "bin":
        b0, bt, bx, btx = map(float, np.asarray(beta, float)[:4])
        p1 = float(expit(b0 + bt * T1 + (bx + btx * T1) * x))
        p0 = float(expit(b0 + bt * T0 + (bx + btx * T0) * x))
        return (p1 * (1.0 - p1) * np.array([1.0, T1, x, T1 * x])
                - p0 * (1.0 - p0) * np.array([1.0, T0, x, T0 * x]))
    return (T1 - T0) * np.array([0.0, 1.0, 0.0, x])


def wald_intervals(ytype, beta, cov, xvals, level=0.95):
    """Delta-method Wald intervals for the CATE at each x: (lower, upper, se)."""
    q = float(stats.norm.ppf(0.5 + level / 2.0))
    lo, hi, se = [], [], []
    for x in xvals:
        tau = cate_from_beta(ytype, beta, x)
        g = cate_grad(ytype, beta, x)
        s = math.sqrt(max(float(g @ cov @ g), 0.0))
        lo.append(tau - q * s)
        hi.append(tau + q * s)
        se.append(s)
    return np.asarray(lo), np.asarray(hi), np.asarray(se)


def rubin_intervals(ytype, betas, covs, n_obs, xvals, level=0.95):
    """Rubin's rules for the CATE (Barnard and Rubin degrees of freedom): (lower, upper, se)."""
    betas = np.stack(betas)
    m = betas.shape[0]
    bbar = betas.mean(axis=0)
    within = np.mean(np.stack(covs), axis=0)
    between = np.cov(betas, rowvar=False, ddof=1)
    nu_com = max(n_obs - betas.shape[1], 1)
    lo, hi, se = [], [], []
    for x in xvals:
        tau = cate_from_beta(ytype, bbar, x)
        g = cate_grad(ytype, bbar, x)
        w_x, b_x = float(g @ within @ g), float(g @ between @ g)
        total = w_x + (1.0 + 1.0 / m) * b_x
        lam = (1.0 + 1.0 / m) * b_x / total if total > 0 else 0.0
        nu_old = (m - 1) / lam ** 2 if lam > 0 else np.inf
        nu_obs = (nu_com + 1.0) / (nu_com + 3.0) * nu_com * (1.0 - lam)
        nu = 1.0 / (1.0 / nu_old + 1.0 / nu_obs)
        q = float(stats.t.ppf(0.5 + level / 2.0, nu))
        s = math.sqrt(max(total, 0.0))
        lo.append(tau - q * s)
        hi.append(tau + q * s)
        se.append(s)
    return np.asarray(lo), np.asarray(hi), np.asarray(se)


# Oracle and complete-case analysis

def oracle_fit(ytype, T, X, Y):
    """Oracle: the outcome model fitted to the complete data."""
    Xmat = design_Y(T, X)
    beta = wlogit_fit(Xmat, Y) if ytype == "bin" else wols_fit(Xmat, Y)
    return beta, coef_cov(ytype, Xmat, Y, beta)


def cca_fit(ytype, T_obs, X_obs, Y_obs):
    """CCA: the outcome model fitted to the complete cases."""
    m = np.isfinite(T_obs) & np.isfinite(X_obs) & np.isfinite(Y_obs)
    Xmat = design_Y(T_obs[m], X_obs[m])
    Y = Y_obs[m]
    beta = wlogit_fit(Xmat, Y) if ytype == "bin" else wols_fit(Xmat, Y)
    return beta, coef_cov(ytype, Xmat, Y, beta)


# Multiple imputation

def _chol_draw(rng, mean, cov):
    """One draw from N(mean, cov)."""
    k = len(mean)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(cov + 1e-8 * np.eye(k))
    return np.asarray(mean, float) + L @ rng.standard_normal(k)


def _draw_regression(vtype, D, v, rng):
    """Posterior draw of the coefficients and residual variance of a regression of v on D."""
    if vtype == "bin":
        b = wlogit_fit(D, v)
        return _chol_draw(rng, b, coef_cov("bin", D, v, b)), None
    b = wols_fit(D, v)
    rss = float(np.sum((v - D @ b) ** 2))
    s2 = rss / rng.chisquare(max(len(v) - D.shape[1], 1))
    return _chol_draw(rng, b, s2 * np.linalg.inv(D.T @ D)), s2


def _log_bernoulli(p, v):
    """log p if v = 1 and log(1 - p) if v = 0."""
    return np.where(v == 1, np.log(np.clip(p, 1e-300, 1.0)),
                    np.log(np.clip(1.0 - p, 1e-300, 1.0)))


def _draw_params(xtype, ttype, ytype, X, T, Y, rng):
    """Draw the parameters of f(x) f(t | x) f(y | x, t) given the completed data."""
    n = len(X)
    prm = {}
    if xtype == "bin":
        s = float(X.sum())
        prm["px"] = float(np.clip(rng.beta(1.0 + s, 1.0 + n - s), 1e-6, 1 - 1e-6))
    else:
        xbar = float(X.mean())
        prm["s2x"] = float(np.sum((X - xbar) ** 2)) / rng.chisquare(n - 1)
        prm["mux"] = float(rng.normal(xbar, math.sqrt(prm["s2x"] / n)))
    prm["alpha"], prm["s2t"] = _draw_regression(ttype, np.column_stack([np.ones(n), X]), T, rng)
    prm["beta"], prm["s2y"] = _draw_regression(ytype, design_Y(T, X), Y, rng)
    return prm


def _log_t_given_x(ttype, t, x, prm):
    """log f(t | x), up to a constant that does not depend on (t, x)."""
    a = prm["alpha"]
    eta = a[0] + a[1] * x
    if ttype == "bin":
        return _log_bernoulli(expit(eta), t)
    return -0.5 * (t - eta) ** 2 / prm["s2t"]


def _log_y_given_xt(ytype, y, x, t, prm):
    """log f(y | x, t) up to a constant; at most zero for a continuous outcome."""
    b = prm["beta"]
    eta = b[0] + b[1] * t + b[2] * x + b[3] * t * x
    if ytype == "bin":
        return _log_bernoulli(expit(eta), y)
    return -0.5 * (y - eta) ** 2 / prm["s2y"]


def _rejection(propose, log_accept, k, rng, grid):
    """Draw one value per unit by rejection sampling, or from a grid after MI_MAX_TRIES rounds."""
    out = np.full(k, np.nan)
    todo = np.ones(k, bool)
    for _ in range(MI_MAX_TRIES):
        if not todo.any():
            break
        cand = propose(todo)
        ok = np.log(rng.uniform(size=cand.size)) < log_accept(todo, cand)
        idx = np.flatnonzero(todo)[ok]
        out[idx] = cand[ok]
        todo[idx] = False
    if todo.any():
        out[todo] = grid(todo)
    return out


def _impute_x(xtype, ttype, ytype, X, T, Y, mis, prm, rng):
    """Draw the missing X from f(x | t, y), proportional to f(x) f(t | x) f(y | x, t)."""
    if not mis.any():
        return X
    t, y = T[mis], Y[mis]
    if xtype == "bin":
        lo = (math.log(prm["px"] / (1 - prm["px"]))
              + _log_t_given_x(ttype, t, 1.0, prm) - _log_t_given_x(ttype, t, 0.0, prm)
              + _log_y_given_xt(ytype, y, 1.0, t, prm) - _log_y_given_xt(ytype, y, 0.0, t, prm))
        X[mis] = (rng.uniform(size=t.size) < expit(lo)).astype(float)
        return X
    if ttype == "cont":
        # Proposal f(x) f(t | x), normal in x; acceptance f(y | x, t).
        a1, a0 = prm["alpha"][1], prm["alpha"][0]
        v = 1.0 / (1.0 / prm["s2x"] + a1 * a1 / prm["s2t"])
        m = v * (prm["mux"] / prm["s2x"] + a1 * (t - a0) / prm["s2t"])
        sd = math.sqrt(v)

        def log_acc(sel, c):
            return _log_y_given_xt(ytype, y[sel], c, t[sel], prm)
    else:
        m = np.full(t.size, prm["mux"])
        sd = math.sqrt(prm["s2x"])

        def log_acc(sel, c):
            return (_log_t_given_x(ttype, t[sel], c, prm)
                    + _log_y_given_xt(ytype, y[sel], c, t[sel], prm))

    def propose(sel):
        return m[sel] + sd * rng.standard_normal(int(sel.sum()))

    def grid(sel):
        g = m[sel][:, None] + sd * np.linspace(-8, 8, 801)[None, :]
        lw = -0.5 * ((g - m[sel][:, None]) / sd) ** 2 + log_acc_grid(sel, g)
        return _sample_rows(g, lw, rng)

    def log_acc_grid(sel, g):
        return np.column_stack([log_acc(sel, g[:, j]) for j in range(g.shape[1])])

    X[mis] = _rejection(propose, log_acc, t.size, rng, grid)
    return X


def _impute_t(ttype, ytype, X, T, Y, mis, prm, rng):
    """Draw the missing T from f(t | x, y), proportional to f(t | x) f(y | x, t)."""
    if not mis.any():
        return T
    x, y = X[mis], Y[mis]
    if ttype == "bin":
        lo = (_log_t_given_x("bin", 1.0, x, prm) - _log_t_given_x("bin", 0.0, x, prm)
              + _log_y_given_xt(ytype, y, x, 1.0, prm) - _log_y_given_xt(ytype, y, x, 0.0, prm))
        T[mis] = (rng.uniform(size=x.size) < expit(lo)).astype(float)
        return T
    m = prm["alpha"][0] + prm["alpha"][1] * x
    sd = math.sqrt(prm["s2t"])

    def log_acc(sel, c):
        return _log_y_given_xt(ytype, y[sel], x[sel], c, prm)

    def propose(sel):
        return m[sel] + sd * rng.standard_normal(int(sel.sum()))

    def grid(sel):
        g = m[sel][:, None] + sd * np.linspace(-8, 8, 801)[None, :]
        lw = (-0.5 * ((g - m[sel][:, None]) / sd) ** 2
              + np.column_stack([log_acc(sel, g[:, j]) for j in range(g.shape[1])]))
        return _sample_rows(g, lw, rng)

    T[mis] = _rejection(propose, log_acc, x.size, rng, grid)
    return T


def _impute_y(ytype, X, T, Y, mis, prm, rng):
    """Draw the missing Y from the outcome model f(y | x, t)."""
    if not mis.any():
        return Y
    b = prm["beta"]
    eta = b[0] + b[1] * T[mis] + b[2] * X[mis] + b[3] * T[mis] * X[mis]
    if ytype == "bin":
        Y[mis] = (rng.uniform(size=eta.size) < expit(eta)).astype(float)
    else:
        Y[mis] = eta + math.sqrt(prm["s2y"]) * rng.standard_normal(eta.size)
    return Y


def _sample_rows(grid, logw, rng):
    """One draw per row from the discrete distribution on that row's grid points."""
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    c = np.cumsum(w, axis=1)
    u = rng.uniform(size=grid.shape[0]) * c[:, -1]
    j = np.minimum((c < u[:, None]).sum(axis=1), grid.shape[1] - 1)
    return grid[np.arange(grid.shape[0]), j]


def mi_fits(xtype, ttype, ytype, T_obs, X_obs, Y_obs, rng):
    """MI under the joint model f(x) f(t | x) f(y | x, t) (Bartlett et al., 2015): the outcome
    coefficients and their covariance in each completed dataset."""
    X0 = np.asarray(X_obs, float)
    T0_obs = np.asarray(T_obs, float)
    Y0 = np.asarray(Y_obs, float)
    mx, mt, my = np.isnan(X0), np.isnan(T0_obs), np.isnan(Y0)

    def init_fill(v0, vtype):
        v = v0.copy()
        mis = np.isnan(v)
        if vtype == "bin":
            p = float(np.clip(np.nanmean(v), 0.001, 1 - 0.001))
            v[mis] = rng.binomial(1, p, size=int(mis.sum()))
        else:
            v[mis] = float(np.nanmean(v))
        return v

    betas, covs = [], []
    for _ in range(MI_IMPUTATIONS):
        X = init_fill(X0, xtype)
        T = init_fill(T0_obs, ttype)
        Y = init_fill(Y0, ytype)
        for _ in range(MI_CYCLES):
            prm = _draw_params(xtype, ttype, ytype, X, T, Y, rng)
            X = _impute_x(xtype, ttype, ytype, X, T, Y, mx, prm, rng)
            T = _impute_t(ttype, ytype, X, T, Y, mt, prm, rng)
            Y = _impute_y(ytype, X, T, Y, my, prm, rng)
        Xmat = design_Y(T, X)
        beta = wlogit_fit(Xmat, Y) if ytype == "bin" else wols_fit(Xmat, Y)
        betas.append(beta)
        covs.append(coef_cov(ytype, Xmat, Y, beta))
    return betas, covs


# Para (Section 4.2)

def _log_expit(z):
    """log expit(z), computed stably."""
    return -np.logaddexp(0.0, -z)


def _best_fit(nll, starts, maxcor=10):
    """Minimize nll (value and gradient) from each starting value and keep the smallest minimum."""
    best = None
    for x0 in starts:
        res = minimize(nll, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": MLE_MAX_ITER, "maxfun": 4 * MLE_MAX_ITER,
                                "ftol": 1e-15, "gtol": MLE_GTOL, "maxcor": maxcor})
        if np.all(np.isfinite(res.x)) and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("the likelihood could not be maximized")
    return best.x


def _response_starts(n_coef, rate, y_col, scale=1.0):
    """Starting values of a response model; the outcome coefficient (column y_col) takes each
    value in RESPONSE_STARTS."""
    base = np.zeros(n_coef)
    base[0] = math.log(rate / (1.0 - rate))
    if y_col is None:
        return [base]
    out = []
    for s in RESPONSE_STARTS:
        b = base.copy()
        b[y_col] = s / scale
        out.append(b)
    return out


def binary_selection_mle(Xo, do, Xm, Vo, V1, V0, off_o=0.0, off1=0.0, off0=0.0, y_col=None):
    """Maximum likelihood for a binary outcome D whose response may depend on D (Section 4.2).

    Xo, do   outcome-model covariates and outcomes of the respondents
    Xm       outcome-model covariates of the nonrespondents
    Vo       response-model covariates of the respondents
    V1, V0   response-model covariates of the nonrespondents, with D set to 1 and to 0
    off_*    offsets added to the response model (sensitivity analysis, Section 4.4)
    y_col    column of D among the response-model covariates (None if absent)

    Returns the outcome coefficients, the response coefficients and the log-likelihood.
    """
    Xo, Xm, Vo, V1, V0 = (np.asarray(a, float) for a in (Xo, Xm, Vo, V1, V0))
    do = np.asarray(do, float)
    pb = Xo.shape[1]

    def nll(par):
        b, f = par[:pb], par[pb:]
        eo, ro = Xo @ b, Vo @ f + off_o
        em, r1, r0 = Xm @ b, V1 @ f + off1, V0 @ f + off0
        l1 = _log_expit(em) + _log_expit(-r1)       # log P(D = 1) P(R = 0 | D = 1)
        l0 = _log_expit(-em) + _log_expit(-r0)      # log P(D = 0) P(R = 0 | D = 0)
        lm = np.logaddexp(l1, l0)
        ll = np.sum(do * eo - np.logaddexp(0.0, eo)) + np.sum(_log_expit(ro)) + np.sum(lm)
        q1 = np.exp(l1 - lm)                        # P(D = 1 | R = 0)
        g_b = Xo.T @ (do - expit(eo)) + Xm.T @ (q1 - expit(em))
        g_f = Vo.T @ expit(-ro) - V1.T @ (q1 * expit(r1)) - V0.T @ ((1.0 - q1) * expit(r0))
        pen = 0.5 * RIDGE * float(par @ par)
        return -ll + pen, -np.concatenate([g_b, g_f]) + RIDGE * par

    beta0 = wlogit_fit(Xo, do)
    rate = float(np.clip(len(Xo) / (len(Xo) + len(Xm)), 1e-3, 1 - 1e-3))
    starts = [np.concatenate([beta0, f0])
              for f0 in _response_starts(Vo.shape[1], rate, y_col)]
    par = _best_fit(nll, starts)
    loglik = -nll(par)[0] + 0.5 * RIDGE * float(par @ par)
    return par[:pb], par[pb:], loglik


def gaussian_selection_mle(Xo, yo, Xm, Ao, Am):
    """Maximum likelihood for a normal outcome Y whose response depends on A and Y, by
    Gauss-Hermite quadrature (Section 4.2). Returns beta."""
    Xo, Xm = np.asarray(Xo, float), np.asarray(Xm, float)
    yo, Ao, Am = (np.asarray(a, float) for a in (yo, Ao, Am))
    nodes, weights = hermgauss(QUAD_POINTS)
    z = math.sqrt(2.0) * nodes
    log_w = np.log(weights / math.sqrt(math.pi))
    pb = Xo.shape[1]
    Vo = np.column_stack([np.ones_like(yo), Ao, yo])

    def nll(par):
        b, log_s, f = par[:pb], par[pb], par[pb + 1:]
        s = math.exp(log_s)
        mo, mm = Xo @ b, Xm @ b
        res = (yo - mo) / s
        ro = Vo @ f
        ym = mm[:, None] + s * z[None, :]                       # quadrature nodes, units x J
        rm = f[0] + f[1] * Am[:, None] + f[2] * ym
        lj = log_w[None, :] + _log_expit(-rm)                   # log w_j P(R = 0 | y_j)
        lm = np.logaddexp.reduce(lj, axis=1)
        ll = (np.sum(-log_s - 0.5 * res ** 2) + np.sum(_log_expit(ro)) + np.sum(lm))
        om = np.exp(lj - lm[:, None]) * (-expit(rm))           # d log L_i / d r_ij
        g_b = Xo.T @ (res / s) + Xm.T @ (f[2] * om.sum(axis=1))
        g_s = np.sum(res ** 2 - 1.0) + f[2] * s * float(np.sum(om * z[None, :]))
        g_f = Vo.T @ expit(-ro) + np.array([om.sum(), float(np.sum(om * Am[:, None])),
                                            float(np.sum(om * ym))])
        pen = 0.5 * RIDGE * float(f @ f)
        grad = -np.concatenate([g_b, [g_s], g_f])
        grad[pb + 1:] += RIDGE * f
        return -ll + pen, grad

    beta0 = wols_fit(Xo, yo)
    log_s0 = 0.5 * math.log(max(w_resid_var(Xo, yo, beta0), 1e-10))
    rate = float(np.clip(yo.size / (yo.size + Xm.shape[0]), 1e-3, 1 - 1e-3))
    sd_y = float(max(np.std(yo), 1e-8))
    starts = [np.concatenate([beta0, [log_s0], f0])
              for f0 in _response_starts(3, rate, 2, scale=sd_y)]
    return _best_fit(nll, starts)[:pb]


def para_beta(xtype, ttype, ytype, dag, T_obs, X_obs, Y_obs, RY):
    """Para: outcome coefficients by maximum likelihood on the units with X and T observed
    (complete-case fit under Assumption 1)."""
    T_obs, X_obs, Y_obs = (np.asarray(a, float) for a in (T_obs, X_obs, Y_obs))
    keep = np.isfinite(T_obs) & np.isfinite(X_obs)
    T, X, Y = T_obs[keep], X_obs[keep], Y_obs[keep]
    obs = np.isfinite(Y) & (np.asarray(RY)[keep] == 1)
    mis = ~obs
    Xo, Xm = design_Y(T[obs], X[obs]), design_Y(T[mis], X[mis])
    if ytype == "bin":
        n_mis = int(mis.sum())
        Vo = design_RY(dag, T[obs], X[obs], Y[obs])
        V1 = design_RY(dag, T[mis], X[mis], np.ones(n_mis))
        V0 = design_RY(dag, T[mis], X[mis], np.zeros(n_mis))
        return binary_selection_mle(Xo, Y[obs], Xm, Vo, V1, V0, y_col=2)[0]
    A = X if dag == "A2" else T
    return gaussian_selection_mle(Xo, Y[obs], Xm, A[obs], A[mis])


# Para (full)

def _state_template(xtype, ttype, ytype, missing, integrate_y=False):
    """Latent states of a missingness pattern as (kind, value) rows for X, T and Y.
    kind: 0 observed, 1 binary value, 2 quadrature node, 3 integrated out."""
    def options(miss, vtype):
        if not miss:
            return [(0, 0)]
        if vtype == "bin":
            return [(1, 0), (1, 1)]
        return [(2, j) for j in range(QUAD_POINTS)]

    ox, ot, oy = (options(m, v) for m, v in zip(missing, (xtype, ttype, ytype)))
    if integrate_y and missing[2]:
        oy = [(3, 0)]
    return np.array([(*a, *b, *c) for a in ox for b in ot for c in oy], int)


def _joint_layout(xtype, ttype, ytype):
    """Positions of the parameter blocks of Para (full), and which blocks are logistic."""
    sizes = ([("ax", 1)] if xtype == "bin" else [("mux", 1), ("sx", 1)]) + [("alpha", 2)] \
        + ([] if ttype == "bin" else [("st", 1)]) + [("beta", 4)] \
        + ([] if ytype == "bin" else [("sy", 1)]) + [("gamma", 3), ("eta", 4), ("phi", 5)]
    pos, out = 0, {}
    for name, m in sizes:
        out[name] = slice(pos, pos + m)
        pos += m
    logistic = ["gamma", "eta", "phi"] + (["ax"] if xtype == "bin" else []) \
        + (["alpha"] if ttype == "bin" else []) + (["beta"] if ytype == "bin" else [])
    mask = np.zeros(pos, bool)
    for name in logistic:
        mask[out[name]] = True
    return out, pos, mask


def _joint_starts(xtype, ttype, ytype, dag, X_obs, T_obs, Y_obs, RX, RT, RY):
    """Starting values of Para (full)."""
    lay, size, _ = _joint_layout(xtype, ttype, ytype)
    th = np.zeros(size)

    def mean_sd(v):
        return float(np.nanmean(v)), float(np.nanstd(v))

    if xtype == "bin":
        px = float(np.clip(mean_sd(X_obs)[0], 0.001, 1 - 0.001))
        th[lay["ax"]] = math.log(px / (1 - px))
    else:
        mu, sd = mean_sd(X_obs)
        th[lay["mux"]] = mu
        th[lay["sx"]] = math.log(max(sd, 1e-4))
    m_tx = np.isfinite(T_obs) & np.isfinite(X_obs)
    Xtx = np.column_stack([np.ones(m_tx.sum()), X_obs[m_tx]])
    if ttype == "bin":
        th[lay["alpha"]] = wlogit_fit(Xtx, T_obs[m_tx])
    else:
        th[lay["alpha"]] = wols_fit(Xtx, T_obs[m_tx])
        s2 = w_resid_var(Xtx, T_obs[m_tx], th[lay["alpha"]], ddof=2)
        th[lay["st"]] = 0.5 * math.log(max(s2, 1e-10))
    m_all = m_tx & np.isfinite(Y_obs)
    Xy = design_Y(T_obs[m_all], X_obs[m_all])
    if ytype == "bin":
        th[lay["beta"]] = wlogit_fit(Xy, Y_obs[m_all])
    else:
        th[lay["beta"]] = wols_fit(Xy, Y_obs[m_all])
        s2 = w_resid_var(Xy, Y_obs[m_all], th[lay["beta"]], ddof=4)
        th[lay["sy"]] = 0.5 * math.log(max(s2, 1e-10))
    th[lay["gamma"].start] = _logit_rate(RX)
    th[lay["eta"].start] = _logit_rate(RT)
    th[lay["phi"].start] = _logit_rate(RY)
    if dag == "A1":
        return [th]
    scale = 1.0 if ytype == "bin" else float(max(mean_sd(Y_obs)[1], 1e-8))
    starts = []
    for s in RESPONSE_STARTS:
        t0 = th.copy()
        t0[lay["phi"].start + 4] = s / scale       # the coefficient of R^Y on Y
        starts.append(t0)
    return starts


def joint_mle_beta(xtype, ttype, ytype, dag, T_obs, X_obs, Y_obs, RX, RT, RY, start=None,
                   return_theta=False):
    """Para (full): maximum likelihood with a model for every component of the joint distribution.
    start: starting value (for a bootstrap resample). Returns beta, and the full parameter
    vector if return_theta."""
    X_obs = np.asarray(X_obs, float)
    T_obs = np.asarray(T_obs, float)
    Y_obs = np.asarray(Y_obs, float)
    RX, RT, RY = np.asarray(RX, int), np.asarray(RT, int), np.asarray(RY, int)
    if start is None:
        starts = _joint_starts(xtype, ttype, ytype, dag, X_obs, T_obs, Y_obs, RX, RT, RY)
    else:
        starts = [np.asarray(start, float).copy()]
    lay, _, ridge_mask = _joint_layout(xtype, ttype, ytype)

    # Each distinct row of observed data enters once, weighted by its multiplicity.
    rows = np.column_stack([X_obs, T_obs, Y_obs])
    rows = np.where(np.isfinite(rows), rows, np.inf)
    rows, mult = np.unique(rows, axis=0, return_counts=True)
    rows = np.where(np.isfinite(rows), rows, np.nan)
    X_obs, T_obs, Y_obs = rows[:, 0], rows[:, 1], rows[:, 2]
    RX, RT, RY = (np.isfinite(v).astype(int) for v in (X_obs, T_obs, Y_obs))
    mult = mult.astype(float)
    n = len(X_obs)

    gh_nodes, gh_w = hermgauss(QUAD_POINTS)
    gh_nodes = math.sqrt(2.0) * gh_nodes
    log_gh_w = np.log(gh_w / math.sqrt(math.pi))

    # Latent states, contiguous by unit
    miss = np.column_stack([~np.isfinite(X_obs), ~np.isfinite(T_obs), ~np.isfinite(Y_obs)])
    templates, blocks = {}, []
    for i in range(n):
        key = tuple(bool(v) for v in miss[i])
        if key not in templates:
            templates[key] = _state_template(xtype, ttype, ytype, key, dag == "A1")
        blocks.append(templates[key])
    counts = np.array([len(b) for b in blocks])
    states = np.vstack(blocks)
    unit = np.repeat(np.arange(n), counts)
    starts_idx = np.concatenate([[0], np.cumsum(counts)[:-1]])
    xk, xi, tk, ti, yk, yi = (states[:, c] for c in range(6))
    xo, to, yo = X_obs[unit], T_obs[unit], Y_obs[unit]
    rx, rt, ry = RX[unit].astype(float), RT[unit].astype(float), RY[unit].astype(float)
    base_logw = sum(np.where(k == 2, log_gh_w[np.clip(j, 0, QUAD_POINTS - 1)], 0.0)
                    for k, j in ((xk, xi), (tk, ti), (yk, yi)))
    zx, zt, zy = (gh_nodes[np.clip(j, 0, QUAD_POINTS - 1)] for j in (xi, ti, yi))
    lat_x, lat_t, lat_y = (k == 2 for k in (xk, tk, yk))          # latent continuous
    y_term = (yk == 0) | (yk == 1)          # states whose outcome density enters the weight
    t_term = (tk == 0) | (tk == 1)
    x_seen = np.isfinite(X_obs)
    xs, ms = X_obs[x_seen], mult[x_seen]
    m_state = mult[unit]

    def nll(th):
        """Minus the penalized log-likelihood and its gradient."""
        a0, a1 = th[lay["alpha"]]
        b = th[lay["beta"]]
        c, e, f = th[lay["gamma"]], th[lay["eta"]], th[lay["phi"]]
        grad = np.zeros_like(th)

        # Values of (X, T, Y) in every state.
        if xtype == "bin":
            xv = np.where(xk == 0, xo, xi.astype(float))
        else:
            mux, sx = float(th[lay["mux"]][0]), math.exp(float(th[lay["sx"]][0]))
            xv = np.where(xk == 0, xo, mux + sx * zx)
        mu_t = a0 + a1 * xv
        if ttype == "bin":
            tv = np.where(tk == 0, to, ti.astype(float))
        else:
            st = math.exp(float(th[lay["st"]][0]))
            tv = np.where(tk == 0, to, mu_t + st * zt)
        eta_y = b[0] + b[1] * tv + b[2] * xv + b[3] * tv * xv
        if ytype == "bin":
            yv = np.where(yk == 0, yo, yi.astype(float))
        else:
            sy = math.exp(float(th[lay["sy"]][0]))
            yv = np.where(yk == 0, yo, eta_y + sy * zy)
        yv = np.where(yk == 3, 0.0, yv)     # placeholder for an integrated outcome

        # Log weight of each state and its derivatives in the state values.
        logw = base_logw.copy()
        dx = np.zeros_like(logw)            # d logw / d x, at fixed (t, y)
        dt = np.zeros_like(logw)            # d logw / d t, at fixed y
        dy = np.zeros_like(logw)            # d logw / d y
        if xtype == "bin":
            ax = float(th[lay["ax"]][0])
            lp1, lp0 = float(_log_expit(ax)), float(_log_expit(-ax))
            logw += np.where(xk == 1, np.where(xv == 1, lp1, lp0), 0.0)
        if ttype == "bin":
            lmt = _log_expit(mu_t)               # log P(T = 1 | x); log P(T = 0 | x) = lmt - mu_t
            logw += np.where(t_term, lmt - (1 - tv) * mu_t, 0.0)
            g_alpha_t = np.where(t_term, tv - np.exp(lmt), 0.0)
        else:
            ut = (tv - mu_t) / st
            logw += np.where(tk == 0, -0.5 * ut ** 2 - math.log(st), 0.0)
            g_alpha_t = np.where(tk == 0, ut / st, 0.0)
        dx += g_alpha_t * a1
        if ytype == "bin":
            lmy = _log_expit(eta_y)
            logw += np.where(y_term, lmy - (1 - yv) * eta_y, 0.0)
            g_beta_y = np.where(y_term, yv - np.exp(lmy), 0.0)
        else:
            uy = (yv - eta_y) / sy
            logw += np.where(yk == 0, -0.5 * uy ** 2 - math.log(sy), 0.0)
            g_beta_y = np.where(yk == 0, uy / sy, 0.0)
        dt += g_beta_y * (b[1] + b[3] * xv)
        dx += g_beta_y * (b[2] + b[3] * tv)

        gl = c[0] + c[1] * xv + c[2] * tv
        hl = e[0] + e[1] * xv + e[2] * tv + e[3] * rx
        if dag == "A1":
            v1, v2 = xv, tv
        elif dag == "A2":
            v1, v2 = xv, yv
        else:
            v1, v2 = tv, yv
        kl = f[0] + f[1] * rx + f[2] * rt + f[3] * v1 + f[4] * v2
        lg, lh, lk = _log_expit(gl), _log_expit(hl), _log_expit(kl)
        logw += (lg - (1 - rx) * gl) + (lh - (1 - rt) * hl) + (lk - (1 - ry) * kl)
        r_x, r_t, r_y = rx - np.exp(lg), rt - np.exp(lh), ry - np.exp(lk)
        dx += r_x * c[1] + r_t * e[1]
        dt += r_x * c[2] + r_t * e[2]
        if dag == "A1":
            dx += r_y * f[3]
            dt += r_y * f[4]
        elif dag == "A2":
            dx += r_y * f[3]
            dy += r_y * f[4]
        else:
            dt += r_y * f[3]
            dy += r_y * f[4]

        # Posterior weights of the states within each unit, and the log-likelihood.
        top = np.maximum.reduceat(logw, starts_idx)
        w = np.exp(logw - np.repeat(top, counts))
        tot = np.add.reduceat(w, starts_idx)
        w = w / np.repeat(tot, counts)
        ll = float(np.dot(mult, top + np.log(tot)))
        w = w * m_state

        # Gradient: posterior means of the derivatives of the log weights.
        def wsum(v):
            return float(np.dot(w, v))

        if ytype == "cont":
            dy_l = np.where(lat_y, dy, 0.0)
            grad[lay["sy"]] += (wsum(dy_l * (yv - eta_y))
                                + wsum(np.where(yk == 0, uy ** 2 - 1, 0.0)))
            g_beta_y = g_beta_y + dy_l       # yv moves one-for-one with eta_y
            dt = dt + dy_l * (b[1] + b[3] * xv)
            dx = dx + dy_l * (b[2] + b[3] * tv)
        grad[lay["beta"]] += np.array([wsum(g_beta_y), wsum(g_beta_y * tv), wsum(g_beta_y * xv),
                                       wsum(g_beta_y * tv * xv)])
        if ttype == "cont":
            dt_l = np.where(lat_t, dt, 0.0)
            grad[lay["st"]] += wsum(dt_l * (tv - mu_t)) + wsum(np.where(tk == 0, ut ** 2 - 1, 0.0))
            g_alpha_t = g_alpha_t + dt_l
            dx = dx + dt_l * a1
        grad[lay["alpha"]] += np.array([wsum(g_alpha_t), wsum(g_alpha_t * xv)])
        if xtype == "cont":
            dx_l = np.where(lat_x, dx, 0.0)
            grad[lay["mux"]] += wsum(dx_l)
            grad[lay["sx"]] += wsum(dx_l * (xv - mux))
        else:
            px = float(expit(ax))
            grad[lay["ax"]] += wsum(np.where(xk == 1, xv - px, 0.0))
        grad[lay["gamma"]] += np.array([wsum(r_x), wsum(r_x * xv), wsum(r_x * tv)])
        grad[lay["eta"]] += np.array([wsum(r_t), wsum(r_t * xv), wsum(r_t * tv), wsum(r_t * rx)])
        grad[lay["phi"]] += np.array([wsum(r_y), wsum(r_y * rx), wsum(r_y * rt), wsum(r_y * v1),
                                      wsum(r_y * v2)])

        # The covariate density of the units with X observed.
        if xtype == "bin":
            ll += float(np.dot(ms, xs * lp1 + (1 - xs) * lp0))
            grad[lay["ax"]] += float(np.dot(ms, xs - px))
        else:
            ux = (xs - mux) / sx
            ll += float(np.dot(ms, -0.5 * ux ** 2 - math.log(sx)))
            grad[lay["mux"]] += float(np.dot(ms, ux / sx))
            grad[lay["sx"]] += float(np.dot(ms, ux ** 2 - 1.0))

        pen = 0.5 * RIDGE * float(np.sum(th[ridge_mask] ** 2))
        return -ll + pen, -grad + RIDGE * np.where(ridge_mask, th, 0.0)

    best = _best_fit(nll, starts, maxcor=FULL_MAXCOR)
    beta = np.asarray(best[lay["beta"]], float)
    return (beta, np.asarray(best, float)) if return_theta else beta


def _logit_rate(r):
    """Logit of a response rate, kept away from 0 and 1."""
    p = float(np.clip(np.mean(r), 1e-3, 1 - 1e-3))
    return math.log(p / (1.0 - p))
