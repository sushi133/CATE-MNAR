"""The nonparametric estimator NP (Sections 4.1 and S4): a logit-series response model fitted by
penalized sieve minimum distance, and a weighted complete-case regression of Y on (T, X).
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.polynomial.hermite_e import hermevander
from scipy.interpolate import SmoothBivariateSpline, UnivariateSpline
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

import exact_inference as xi
from dgp import T0, T1, expit


@dataclass(frozen=True)
class LogitHP:
    """Tuning of the logit-series response model; the defaults are the fixed tuning of Table S1."""

    J_y: int = 3              # terms in a continuous outcome
    J_w: int = 2              # terms in a continuous conditioning variable
    K_w: int = 3              # instrument terms in a continuous conditioning variable
    K_z: int = 4              # instrument terms in a continuous shadow variable
    kappa: float = 1.0        # penalty on the terms beyond the additive logit-linear model
    theta_max: float = 15.0   # bound on each coefficient


TUNING = LogitHP()


def outcome_smoothing(xtype, ttype, ytype):
    """Smoothing b_out of the outcome regression (doubled for binary Y with X and T continuous)."""
    return 2.0 if ytype == "bin" and xtype == "cont" and ttype == "cont" else 1.0


# Bases

def safe_std(x):
    s = float(np.std(np.asarray(x, float)))
    return s if s > 1e-8 else 1.0


def basis_1d(v, vtype, dim, mean, std):
    """(1, v) for a binary argument, Hermite polynomials of the standardized value for a
    continuous one, and the degree of each column."""
    v = np.asarray(v, float).reshape(-1)
    if vtype == "bin":
        b = (v > 0.5).astype(float)
        return np.column_stack([np.ones_like(b), b]), np.array([0, 1])
    u = (v - mean) / max(std, 1e-8)
    return hermevander(u, int(dim) - 1), np.arange(int(dim))


def row_kron(A, B):
    """Row-wise Kronecker product: the tensor-product basis."""
    return (A[:, :, None] * B[:, None, :]).reshape(A.shape[0], A.shape[1] * B.shape[1])


def roles(design):
    """The types of (W, Z) under the design's assumption."""
    if design.dag == "A2":
        return design.xtype, design.ttype
    return design.ttype, design.xtype


def completeness_fails(design):
    """Assumption 2 or 3 with a binary shadow variable and a continuous outcome."""
    return (design.dag in ("A2", "A3") and design.ytype == "cont"
            and roles(design)[1] == "bin")


def is_exact(design):
    """Assumption 2 or 3 with X, T and Y binary: the exact 2 x 2 systems."""
    return design.dag in ("A2", "A3") and design.xtype == design.ttype == design.ytype == "bin"


def _complete_cases(data):
    Xo, To, Yo = data["X_obs"], data["T_obs"], data["Y_obs"]
    return ((data["RX"] == 1) & (data["RT"] == 1) & (data["RY"] == 1)
            & np.isfinite(Xo) & np.isfinite(To) & np.isfinite(Yo))


# Response model

@dataclass
class LogitModel:
    """A fitted logit-series response model."""

    hp: LogitHP
    wtype: str
    ytype: str
    J_y: int
    y_mean: float
    y_std: float
    w_mean: float
    w_std: float
    theta: np.ndarray


def fit_logit_response(data, design, hp):
    """Fit the logit-series response model on the units with X and T observed."""
    if completeness_fails(design):
        raise ValueError("completeness fails: the response probability is not identified")
    W, Z = ((data["X_obs"], data["T_obs"]) if design.dag == "A2"
            else (data["T_obs"], data["X_obs"]))
    wtype, ztype = roles(design)
    keep = (data["RX"] == 1) & (data["RT"] == 1) & np.isfinite(W) & np.isfinite(Z)
    Wk, Zk, Yk = W[keep], Z[keep], data["Y_obs"][keep]
    R = ((data["RY"][keep] == 1) & np.isfinite(Yk)).astype(float)
    resp = R == 1.0
    n = int(Wk.size)
    cont_y = design.ytype == "cont"
    y_mean = float(np.mean(Yk[resp])) if cont_y else 0.0
    y_std = safe_std(Yk[resp]) if cont_y else 1.0
    w_mean, w_std = float(np.mean(Wk)), safe_std(Wk)
    z_mean, z_std = float(np.mean(Zk)), safe_std(Zk)
    J_y = int(hp.J_y) if cont_y else 2

    # Response basis; only the respondents' rows enter the moments.
    G, deg_g = basis_1d(Wk, wtype, hp.J_w, w_mean, w_std)
    H, deg_h = basis_1d(np.where(resp, Yk, y_mean), design.ytype, J_y, y_mean, y_std)
    Phi = row_kron(G, H)
    Phi[~resp] = 0.0
    # Penalized terms (the set C of Section 4.1)
    deg_w, deg_y = np.repeat(deg_g, deg_h.size), np.tile(deg_h, deg_g.size)
    any_cont = wtype == "cont" or cont_y
    pen_idx = np.where((deg_w >= 2) | (deg_y >= 2) | ((deg_w >= 1) & (deg_y >= 1) & any_cont))[0]
    level = (deg_w == 0) & (deg_y == 0)

    Q, _ = basis_1d(Wk, wtype, hp.K_w, w_mean, w_std)
    V, _ = basis_1d(Zk, ztype, hp.K_z, z_mean, z_std)
    U = row_kron(Q, V)
    k, p = U.shape[1], Phi.shape[1]
    sqrt_kappa = math.sqrt(max(hp.kappa, 0.0))
    bound = float(hp.theta_max)
    chol = [None]

    def rho_zeta(theta):
        zeta = np.exp(-np.clip(Phi @ theta, -50.0, 50.0))
        return R * (1.0 + zeta) - 1.0, zeta

    def fun(theta):
        rho, _ = rho_zeta(theta)
        m = math.sqrt(n) * solve_triangular(chol[0], U.T @ rho / n, lower=True)
        return np.concatenate([m, sqrt_kappa * theta[pen_idx]])

    def jac(theta):
        _, zeta = rho_zeta(theta)
        dm = -(U.T @ (Phi * (R * zeta)[:, None])) / n
        pen = np.zeros((pen_idx.size, p))
        pen[np.arange(pen_idx.size), pen_idx] = sqrt_kappa
        return np.vstack([math.sqrt(n) * solve_triangular(chol[0], dm, lower=True), pen])

    def solve(S, ridge, start):
        chol[0] = np.linalg.cholesky(S + ridge * np.trace(S) / k * np.eye(k))
        return least_squares(fun, start, jac=jac, bounds=(-bound, bound), method="trf",
                             x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12,
                             max_nfev=500).x

    rate = float(np.clip(np.mean(R), 1e-3, 1 - 1e-3))
    theta = np.zeros(p)
    theta[level] = math.log(rate / (1.0 - rate))
    theta = solve(U.T @ U / n, 1e-10, theta)                      # first step
    rho1, _ = rho_zeta(np.clip(theta, -bound + 1e-3, bound - 1e-3))
    theta = solve((U * (rho1 ** 2)[:, None]).T @ U / n, 1e-8, theta)   # efficient weight
    return LogitModel(hp, wtype, design.ytype, J_y, y_mean, y_std, w_mean, w_std, theta)


def logit_weights(model, data, design):
    """The weights 1 / pi(W, Y) = 1 + exp(-phi' theta) of the complete cases."""
    cc = _complete_cases(data)
    W = data["X_obs"] if design.dag == "A2" else data["T_obs"]
    G, _ = basis_1d(W[cc], model.wtype, model.hp.J_w, model.w_mean, model.w_std)
    H, _ = basis_1d(data["Y_obs"][cc], model.ytype, model.J_y, model.y_mean, model.y_std)
    return 1.0 + np.exp(-np.clip(row_kron(G, H) @ model.theta, -50.0, 50.0)), cc


def exact_weights(data, design):
    """Weights 1 + zeta_s(Y) of the complete cases, with the odds of each stratum s of W from
    its exact system."""
    cc = _complete_cases(data)
    W, Z = ((data["X_obs"], data["T_obs"]) if design.dag == "A2"
            else (data["T_obs"], data["X_obs"]))
    keep = (data["RX"] == 1) & (data["RT"] == 1)
    Ycc = data["Y_obs"][cc] > 0.5
    w = np.ones(int(cc.sum()))
    for s in (0.0, 1.0):
        st = keep & (W == s)
        zeta, _ = xi.exact_odds(Z[st], data["RY"][st], data["Y_obs"][st])
        sel = W[cc] == s
        w[sel] = 1.0 + np.where(Ycc[sel], zeta[1], zeta[0])
    return w, cc


def estimate(data, design, xvals, hp=TUNING, b_out=None):
    """NP at each covariate value in xvals: a weighted complete-case regression (unweighted
    under Assumption 1)."""
    if b_out is None:
        b_out = outcome_smoothing(design.xtype, design.ttype, design.ytype)
    if design.dag == "A1":
        cc = _complete_cases(data)
        w = np.ones(int(cc.sum()))
    elif is_exact(design):
        w, cc = exact_weights(data, design)
    else:
        w, cc = logit_weights(fit_logit_response(data, design, hp), data, design)
    Xc, Tc, Yc = data["X_obs"][cc], data["T_obs"][cc], data["Y_obs"][cc]
    return np.asarray([cate_from_data(Xc, Tc, Yc, w, replace(design, x_ref=float(x)), b_out)
                       for x in xvals], float)


# Weighted outcome regression

def silverman_bw(x):
    """Normal-reference bandwidth 1.06 sd n^(-1/5)."""
    x = np.asarray(x, float)
    if x.size <= 1:
        return 1.0
    return 1.06 * safe_std(x) * (x.size ** (-1.0 / 5.0))


def fit_spline_1d(x, y, w, s):
    """Weighted smoothing spline through the weighted cell means, with smoothing s."""
    x, y, w = (np.asarray(v, float).reshape(-1) for v in (x, y, w))
    order = np.argsort(x)
    x, y, w = x[order], y[order], w[order]
    xu, inv = np.unique(x, return_inverse=True)
    if xu.size < 6:
        return None
    w_sum = np.bincount(inv, weights=w)
    y_bar = np.bincount(inv, weights=w * y) / w_sum
    return UnivariateSpline(xu, y_bar, w=np.sqrt(w_sum), s=float(max(s, 0.0)))


def _weighted_mean(y, w):
    y = np.asarray(y, float).reshape(-1)
    w = np.asarray(w, float).reshape(-1)
    s = float(np.sum(w))
    return float(np.sum(w * y) / s) if s > 0 else float("nan")


def fit_weighted_logit(X, y, w, ridge=1e-6, max_iter=50):
    """Weighted logistic regression by iteratively reweighted least squares."""
    X = np.asarray(X, float)
    y = np.asarray(y, float).reshape(-1)
    w = np.asarray(w, float).reshape(-1)
    good = np.isfinite(X).all(axis=1) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    X, y, w = X[good], y[good], w[good]
    n, p = X.shape
    if n < p + 5:
        return None

    eps = 1e-6
    m = float(np.clip(_weighted_mean(y, w), eps, 1.0 - eps))
    beta = np.zeros(p)
    beta[0] = math.log(m / (1.0 - m))

    for _ in range(int(max_iter)):
        eta = X @ beta
        p_hat = np.clip(expit(eta), eps, 1.0 - eps)
        v = p_hat * (1.0 - p_hat)
        W = w * v
        if float(np.max(W)) <= 1e-14:
            return beta
        z = eta + (y - p_hat) / v
        XT_W = X.T * W[None, :]
        beta_new = np.linalg.solve(XT_W @ X + ridge * np.eye(p), XT_W @ z)
        if float(np.max(np.abs(beta_new - beta))) < 1e-8:
            return beta_new
        beta = beta_new
    return beta


def local_logistic(args, y, w, point, bws):
    """Local logistic fit at a point, with a Gaussian product kernel of bandwidths bws."""
    u = [(np.asarray(a, float).reshape(-1) - float(a0)) / float(max(bw, 1e-8))
         for a, a0, bw in zip(args, point, bws)]
    ww = np.asarray(w, float).reshape(-1) * np.exp(-0.5 * sum(v * v for v in u))
    beta = fit_weighted_logit(np.column_stack([np.ones_like(u[0]), *u]), y, ww)
    if beta is None:
        return float(_weighted_mean(y, ww))
    return float(expit(np.array([beta[0]]))[0])


def cate_from_data(X, T, Y, w, design, b_out):
    """CATE at design.x_ref from the complete cases with weights w: weighted cell means, a local
    linear logistic fit (binary Y) or a cubic smoothing spline (continuous Y)."""
    X, T, Y, w = (np.asarray(v, float) for v in (X, T, Y, w))
    m = np.isfinite(X) & np.isfinite(T) & np.isfinite(Y) & np.isfinite(w) & (w > 0)
    X, T, Y, w = X[m], T[m], Y[m], w[m]
    xtype, ttype = design.xtype, design.ttype
    x_ref = float(design.x_ref)
    binary_y = design.ytype == "bin"
    if binary_y:
        Y = (Y > 0.5).astype(float)

    if xtype == "bin" and ttype == "bin":
        sel1 = (X == x_ref) & (T == T1)
        sel0 = (X == x_ref) & (T == T0)
        return _weighted_mean(Y[sel1], w[sel1]) - _weighted_mean(Y[sel0], w[sel0])

    if binary_y:
        bw_mult = float(max(b_out, 1e-8))
        if xtype == "bin":
            sel = X == x_ref
            bw_t = bw_mult * silverman_bw(T[sel])
            return (local_logistic([T[sel]], Y[sel], w[sel], [T1], [bw_t])
                    - local_logistic([T[sel]], Y[sel], w[sel], [T0], [bw_t]))
        if ttype == "bin":
            out = {}
            for tv in (T0, T1):
                sel = T == tv
                bw_x = bw_mult * silverman_bw(X[sel])
                out[tv] = local_logistic([X[sel]], Y[sel], w[sel], [x_ref], [bw_x])
            return out[T1] - out[T0]
        bws = [bw_mult * silverman_bw(X), bw_mult * silverman_bw(T)]
        return (local_logistic([X, T], Y, w, [x_ref, T1], bws)
                - local_logistic([X, T], Y, w, [x_ref, T0], bws))

    if xtype == "bin":
        sel = X == x_ref
        s_val = float(b_out * np.sum(w[sel]) * np.var(Y[sel]))
        sp = fit_spline_1d(T[sel], Y[sel], w[sel], s_val)
        return float(sp(T1) - sp(T0))
    if ttype == "bin":
        out = {}
        for tv in (T0, T1):
            sel = T == tv
            s_val = float(b_out * np.sum(w[sel]) * np.var(Y[sel]))
            sp = fit_spline_1d(X[sel], Y[sel], w[sel], s_val)
            out[tv] = float(sp(x_ref))
        return out[T1] - out[T0]
    s_val = float(b_out * np.sum(w) * np.var(Y))
    sp2 = SmoothBivariateSpline(X, T, Y, w=np.sqrt(w), s=s_val)
    return float(sp2(x_ref, T1)[0, 0] - sp2(x_ref, T0)[0, 0])
