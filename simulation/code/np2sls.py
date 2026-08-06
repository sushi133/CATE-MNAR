"""The NP estimator of Section 4.1, the nonparametric 2SLS implementation of Theorems 2
and 3.

It solves the Fredholm equation for the outcome-response mechanism, then reweights the
complete-case outcome regression. All steps use only the units with covariates and
treatment observed.

W is the conditioning argument and Z the shadow variable: W = X and Z = T under Assumption 2,
W = T and Z = X under Assumption 3. The unknown is the response-odds function zeta(w, y), and
the complete-case weight is 1 + zeta(w, y). The supports of Y and W set the form of the solve:

    Y and W discrete   exact finite system per stratum of W, under zeta >= 0
    Y continuous       Hermite sieve in y, regularized by the compactness bound B
    W continuous       a second Hermite sieve in w, giving the tensor-product sieve
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import SmoothBivariateSpline, UnivariateSpline
from scipy.optimize import nnls

from dgp import T0, T1, expit

# Floor and ceiling for the smoothed outcome probability in the first stage.
PROB_CLIP_EPS = 1e-4

# The roughness penalty uses derivatives up to second order.
PENALTY_ORDER = 2


@dataclass
class Step2HP:
    """Fixed tuning of the response-odds solve (Table S1)."""

    J: int          # outcome sieve dimension J_y
    J_w: int        # conditioning sieve dimension
    B: float        # compactness bound
    bw_mult: float  # first-stage bandwidth, as a multiple of Silverman's rule


@dataclass
class Step2Model:
    """The fitted response odds zeta(w, y), with the basis standardizations and the relative
    residual norm reported as an NP diagnostic. The coefficients sit in theta when W is
    continuous and in beta_by_w, one vector per stratum of W, otherwise; beta_raw_by_w holds
    the unconstrained counterpart used for Raw viol.%."""

    hp: Step2HP
    y_mean: float
    y_std: float
    w_mean: float
    w_std: float
    theta: object = None
    beta_by_w: object = None
    beta_raw_by_w: object = None
    rel_resid_norm: float = float("nan")


# Kernel smoothing

def safe_std(x):
    """Standard deviation, floored away from zero for use as a scale."""
    s = float(np.std(np.asarray(x, float)))
    return s if s > 1e-8 else 1.0


def silverman_bw(x):
    """Silverman's rule-of-thumb bandwidth."""
    x = np.asarray(x, float)
    if x.size <= 1:
        return 1.0
    return 1.06 * safe_std(x) * (x.size ** (-1.0 / 5.0))


def gaussian(u):
    """Standard normal kernel."""
    u = np.asarray(u, float)
    return np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)


def kde_1d(z, grid, bw):
    """Kernel density estimate on a grid."""
    z = np.asarray(z, float).reshape(-1)
    grid = np.asarray(grid, float).reshape(-1)
    h = float(max(bw, 1e-6))
    return np.mean(gaussian((grid[:, None] - z[None, :]) / h), axis=1) / h


def nadaraya_watson_1d(x, Y, x_eval, bw):
    """Local-constant Gaussian-kernel regression (Yang et al. 2019)."""
    x = np.asarray(x, float).reshape(-1)
    x_eval = np.asarray(x_eval, float).reshape(-1)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    bw = float(max(bw, 1e-8))
    empty_cell = np.nan_to_num(np.nanmean(Y, axis=0))
    out = np.empty((x_eval.size, Y.shape[1]), float)
    for i, x0 in enumerate(x_eval):
        u = (x - x0) / bw
        w = np.exp(-0.5 * u * u)
        s0 = float(np.sum(w))
        out[i] = ((w[:, None] * Y).sum(axis=0) / s0) if s0 > 1e-10 else empty_cell
    return out


# Outcome basis and roughness penalty

def hermite_vander(u, deg):
    """The outcome basis of Section 4.1, h_j(u) = exp(-u^2) u^(j-1) for j = 1, ..., deg + 1,
    evaluated on a standardized argument. Taken from Yang et al. (2019)."""
    u = np.asarray(u, float).reshape(-1)
    H = np.empty((u.size, deg + 1), float)
    H[:, 0] = np.exp(-(u ** 2))
    for k in range(1, deg + 1):
        H[:, k] = H[:, k - 1] * u
    return H


def y_basis_dim(ytype, J):
    """Number of outcome columns in the system: two for a binary outcome, J_y for a
    continuous one."""
    return 2 if ytype == "bin" else int(J)


def finite_y_codes(y):
    """Support indices of a binary outcome."""
    y = np.asarray(y, float)
    return (np.where(np.isfinite(y), y, 0.0) > 0.5).astype(int)


def y_columns(y, J, ytype, y_mean, y_std):
    """Support indicators for a binary outcome, or the Hermite sieve basis on the
    standardized continuous outcome."""
    y = np.asarray(y, float)
    if ytype == "bin":
        codes = finite_y_codes(y)
        out = np.zeros((codes.size, 2), float)
        out[np.arange(codes.size), codes] = 1.0
        return out

    y_filled = np.where(np.isfinite(y), y, y_mean)
    return hermite_vander((y_filled - y_mean) / max(y_std, 1e-8), int(J) - 1)


def _envelope_poly_coeff(k, deriv):
    """Coefficients of the polynomial part of the `deriv`-th derivative of exp(-u^2) u^k.
    Differentiating changes only the polynomial, so the roughness penalty of Section S4 is
    built exactly rather than numerically."""
    c = np.zeros(k + 1, float)
    c[k] = 1.0
    for _ in range(int(deriv)):
        dc = np.array([j * c[j] for j in range(1, c.size)], float) if c.size > 1 else np.array([0.0])
        length = c.size + 1
        dc = np.pad(dc, (0, max(0, length - dc.size)))
        uc = np.pad(np.concatenate(([0.0], c)), (0, max(0, length - (c.size + 1))))
        c = dc - 2.0 * uc
        while c.size > 1 and abs(c[-1]) < 1e-14:
            c = c[:-1]
    return c


@lru_cache(maxsize=512)
def _envelope_deriv_coeffs(deg, deriv):
    """Cached polynomial parts for every basis function up to the given degree."""
    return tuple(tuple(_envelope_poly_coeff(k, deriv)) for k in range(int(deg) + 1))


def envelope_deriv_vander(u, deg, deriv):
    """The `deriv`-th derivative of the basis, evaluated at u."""
    u = np.asarray(u, float).reshape(-1)
    coeffs = _envelope_deriv_coeffs(int(deg), int(deriv))
    P = np.column_stack([np.polynomial.polynomial.polyval(u, np.asarray(c)) for c in coeffs])
    return np.exp(-(u ** 2))[:, None] * P


@lru_cache(maxsize=256)
def lambda_matrix_1d(J, order=PENALTY_ORDER, quad_L=8.0, quad_n=401, delta0=2.0, ridge=1e-10):
    """The roughness penalty Lambda of Section S4, over the outcome basis alone."""
    J = int(J)
    x, w = np.polynomial.legendre.leggauss(int(quad_n))
    u = quad_L * x
    wt = quad_L * w * (1.0 + u * u) ** delta0
    Lam = np.zeros((J, J), float)
    for d in range(int(order) + 1):
        D = envelope_deriv_vander(u, J - 1, d)
        Lam += D.T @ (wt[:, None] * D)
    Lam = 0.5 * (Lam + Lam.T)
    return Lam + ridge * (float(np.trace(Lam)) / J) * np.eye(J)


@lru_cache(maxsize=256)
def lambda_matrix_tensor(J_w, J_y, order=PENALTY_ORDER, quad_L=8.0, quad_n=121, delta0=2.0,
                         ridge=1e-10):
    """The roughness penalty Lambda of Section S4, over the tensor-product sieve in
    (w, y), used when the conditioning variable is continuous."""
    J_w, J_y = int(J_w), int(J_y)
    x, w = np.polynomial.legendre.leggauss(int(quad_n))
    u = quad_L * x
    wq = quad_L * w
    W = (wq[:, None] * wq[None, :]) * (1.0 + u[:, None] ** 2 + u[None, :] ** 2) ** delta0
    wt = W.reshape(-1)

    D_w = [envelope_deriv_vander(u, J_w - 1, d) for d in range(int(order) + 1)]
    D_y = [envelope_deriv_vander(u, J_y - 1, d) for d in range(int(order) + 1)]

    P = J_w * J_y
    Lam = np.zeros((P, P), float)
    for d1 in range(int(order) + 1):
        for d2 in range(int(order) + 1 - d1):
            V = (D_w[d1][:, None, :, None] * D_y[d2][None, :, None, :]).reshape(u.size * u.size, P)
            Lam += V.T @ (wt[:, None] * V)
    Lam = 0.5 * (Lam + Lam.T)
    return Lam + ridge * (float(np.trace(Lam)) / P) * np.eye(P)


# Least-squares solvers

def _quad_form(beta, Lam):
    """The penalty value beta' Lambda beta."""
    beta = np.asarray(beta, float).reshape(-1)
    return float(beta.T @ (Lam @ beta))


def solve_compact_ls(A, b, Lam, B):
    """The regularized sieve solve of Section 4.1: minimize ||b - A beta||^2 subject to the
    compactness bound beta' Lam beta <= B. Returns the least-squares fit when it already
    satisfies the bound, and otherwise a penalized fit that meets it with equality."""
    A = np.asarray(A, float)
    b = np.asarray(b, float).reshape(-1)
    p = A.shape[1]

    good = np.isfinite(A).all(axis=1) & np.isfinite(b)
    A, b = A[good], b[good]
    if A.shape[0] < 2:
        return np.full(p, np.nan)

    beta0 = np.linalg.lstsq(A, b, rcond=None)[0]
    if not np.isfinite(beta0).all():
        return np.full(p, np.nan)
    if _quad_form(beta0, Lam) <= float(B) + 1e-10:
        return beta0

    AtA = A.T @ A + 1e-12 * np.eye(p)
    Atb = A.T @ b

    def beta_for(lam):
        return np.linalg.solve(AtA + lam * Lam, Atb)

    lam_lo, lam_hi = 0.0, 1e-8
    beta_hi = beta_for(lam_hi)
    while _quad_form(beta_hi, Lam) > B and lam_hi < 1e16:
        lam_hi *= 2.0
        beta_hi = beta_for(lam_hi)

    for _ in range(80):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        beta_mid = beta_for(lam_mid)
        if _quad_form(beta_mid, Lam) > B:
            lam_lo = lam_mid
        else:
            lam_hi, beta_hi = lam_mid, beta_mid
    return beta_hi


def solve_nonneg_ls(A, b):
    """The exact finite-support solve of Section 4.1, which imposes zeta >= 0 directly.
    Returns the constrained solution used by the estimator and its unconstrained counterpart.
    The constraint is built in, so Raw viol.% is not reported for these cells."""
    A = np.asarray(A, float)
    b = np.asarray(b, float).reshape(-1)

    beta_raw = np.linalg.lstsq(A, b, rcond=None)[0]
    if np.isfinite(beta_raw).all() and np.all(beta_raw >= -1e-10):
        return np.maximum(beta_raw, 0.0), beta_raw

    # A near-singular system is not passed to the iterative solver; clip least squares.
    sv = np.linalg.svd(A.T @ A, compute_uv=False)
    if not (sv[0] > 0 and (sv[-1] / sv[0]) > 1e-12):
        return np.maximum(np.nan_to_num(beta_raw), 0.0), beta_raw
    return np.maximum(nnls(A, b)[0], 0.0), beta_raw


# Smoothers used by the final weighted outcome regression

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
    """Weighted mean, returning NaN when the weights sum to zero."""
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


def local_logistic_1d(x, y, w, x0, bw):
    """Local logistic fit at x0, for a binary outcome with one continuous argument."""
    u = (np.asarray(x, float).reshape(-1) - float(x0)) / float(max(bw, 1e-8))
    ww = np.asarray(w, float).reshape(-1) * np.exp(-0.5 * u * u)
    beta = fit_weighted_logit(np.column_stack([np.ones_like(u), u]), y, ww)
    if beta is None:
        return float(_weighted_mean(y, ww))
    return float(expit(np.array([beta[0]]))[0])


def local_logistic_2d(x, t, y, w, x0, t0, bw_x, bw_t):
    """Local logistic fit at (x0, t0), for a binary outcome with X and T continuous."""
    ux = (np.asarray(x, float).reshape(-1) - float(x0)) / float(max(bw_x, 1e-8))
    ut = (np.asarray(t, float).reshape(-1) - float(t0)) / float(max(bw_t, 1e-8))
    ww = np.asarray(w, float).reshape(-1) * np.exp(-0.5 * (ux * ux + ut * ut))
    beta = fit_weighted_logit(np.column_stack([np.ones_like(ux), ux, ut]), y, ww)
    if beta is None:
        return float(_weighted_mean(y, ww))
    return float(expit(np.array([beta[0]]))[0])


# First stage: the response-odds system

def _rel_resid_norm(A, b, beta):
    """Relative residual norm of a fitted system, ||A beta - b|| / ||b||."""
    A = np.asarray(A, float)
    b = np.asarray(b, float).reshape(-1)
    beta = np.asarray(beta, float).reshape(-1)
    if not np.isfinite(beta).all():
        return float("nan")
    good = np.isfinite(A).all(axis=1) & np.isfinite(b)
    A, b = A[good], b[good]
    if A.shape[0] == 0:
        return float("nan")
    resid = float(np.linalg.norm(A @ beta - b, 2))
    return resid / max(float(np.linalg.norm(b, 2)), 1e-12)


def components_for_stratum(Z, Y, R, mask, ztype, ytype, z_grid, hp, y_mean, y_std):
    """The first-stage quantities of Section S4 within one stratum of a discrete W: the
    non-response probability at each shadow value, the response probability, and the
    outcome-basis moments H. These are cell proportions when the shadow variable is
    discrete and kernel estimates when it is continuous."""
    Z, Y, R = np.asarray(Z, float), np.asarray(Y, float), np.asarray(R, float)
    Zw, Yw, Rw = Z[mask], Y[mask], R[mask]
    J_eff = y_basis_dim(ytype, hp.J)
    z_grid = np.asarray(z_grid, float).reshape(-1)

    resp = (Rw == 1) & np.isfinite(Yw)
    if np.sum(resp) >= 5:
        H_marginal = np.mean(y_columns(Yw[resp], J_eff, ytype, y_mean, y_std), axis=0)
    else:
        H_marginal = np.zeros(J_eff)
        H_marginal[0] = 1.0

    if ztype == "bin":
        z_vals = np.array([0.0, 1.0])
        p_nonresp = np.array([np.mean((Rw == 0) & (Zw == z)) for z in z_vals], float)

        if ytype == "bin":
            # Exact finite-support equations, whose columns are the responder masses at
            # Y = 0 and Y = 1, so the unknowns are zeta(y=0) and zeta(y=1) directly.
            H = np.zeros((2, 2), float)
            y_id = finite_y_codes(Yw)
            for i, z in enumerate(z_vals):
                mz = (Zw == z) & (Rw == 1) & np.isfinite(Yw)
                H[i, 0] = float(np.mean(mz & (y_id == 0)))
                H[i, 1] = float(np.mean(mz & (y_id == 1)))
            p_resp = np.ones(2, float)
        else:
            p_resp = np.array([np.mean((Rw == 1) & (Zw == z)) for z in z_vals], float)
            H = np.tile(H_marginal, (2, 1))
            for i, z in enumerate(z_vals):
                rr = (Rw == 1) & (Zw == z) & np.isfinite(Yw)
                if np.sum(rr) >= 5:
                    H[i] = np.mean(y_columns(Yw[rr], J_eff, ytype, y_mean, y_std), axis=0)

        # One row per evaluation point of the shadow variable.
        z_id = (z_grid > 0.5).astype(int)
        return p_nonresp[z_id], p_resp[z_id], H[z_id]

    hz = silverman_bw(Zw[np.isfinite(Zw)]) * hp.bw_mult
    f0 = kde_1d(Zw[Rw == 0], z_grid, hz)
    f1 = kde_1d(Zw[Rw == 1], z_grid, hz)
    p_nonresp = float(np.mean(Rw == 0)) * f0
    p_resp = float(np.mean(Rw == 1)) * f1

    H = np.tile(H_marginal, (z_grid.size, 1))
    Zr, Yr = Zw[resp], Yw[resp]
    if Zr.size >= 10:
        if ytype == "bin":
            yb = (Yr > 0.5).astype(float)
            m_y = nadaraya_watson_1d(Zr, yb, z_grid, max(hz, 1e-8))[:, 0]
            m_y = np.clip(m_y, PROB_CLIP_EPS, 1 - PROB_CLIP_EPS)
            H[:, 0], H[:, 1] = 1 - m_y, m_y
        else:
            H[:] = nadaraya_watson_1d(Zr, y_columns(Yr, J_eff, ytype, y_mean, y_std),
                                      z_grid, max(hz, 1e-8))

    return p_nonresp, p_resp, H


def moments_tensor(W, Z, Y, R, w_eval, z_eval, ztype, ytype, hp, y_mean, y_std, block=512):
    """The same first-stage quantities for a continuous conditioning variable, estimated with
    a product kernel over (w, z): the outcome-basis moments H(w, z) and the matching
    non-response probability."""
    W, Z, Y, R, w_eval, z_eval = (np.asarray(v, float).reshape(-1)
                                  for v in (W, Z, Y, R, w_eval, z_eval))

    J_eff = y_basis_dim(ytype, hp.J)
    den0 = np.full(w_eval.size, np.nan)
    numH = np.full((w_eval.size, J_eff), np.nan)

    hw = max(silverman_bw(W[np.isfinite(W)]) * hp.bw_mult, 1e-8)
    hz = None if ztype == "bin" else max(silverman_bw(Z[np.isfinite(Z)]) * hp.bw_mult, 1e-8)

    PhiY = np.zeros((W.size, J_eff), float)
    resp = (R == 1.0) & np.isfinite(Y)
    PhiY[resp] = y_columns(Y[resp], J_eff, ytype, y_mean, y_std)
    nonresp = 1.0 - R

    idx = np.where(np.isfinite(w_eval) & np.isfinite(z_eval))[0]
    for start in range(0, idx.size, int(block)):
        ii = idx[start: start + int(block)]
        wb, zb = w_eval[ii], z_eval[ii]
        Kw = gaussian((wb[:, None] - W[None, :]) / hw) / hw
        if ztype == "bin":
            Kz = (zb[:, None] == Z[None, :]).astype(float)
        else:
            Kz = gaussian((zb[:, None] - Z[None, :]) / hz) / hz
        K = Kw * Kz
        den0[ii] = (K @ nonresp) / W.size
        numH[ii] = (K @ PhiY) / W.size

    return den0, numH


def fit_step2_model(data, design, hp):
    """First stage of Section 4.1: solve the Fredholm equation for the response odds
    zeta(w, y), by the exact system or the regularized sieve as the supports require."""
    Xo, To, Yo = data["X_obs"], data["T_obs"], data["Y_obs"]
    RX, RT, RY = data["RX"], data["RT"], data["RY"]

    if design.dag == "A2":
        W, Z, wtype, ztype = Xo, To, design.xtype, design.ttype
    else:
        W, Z, wtype, ztype = To, Xo, design.ttype, design.xtype

    keep = (RX == 1) & (RT == 1) & np.isfinite(W) & np.isfinite(Z)
    Wk, Zk, Yk, Rk = W[keep], Z[keep], Yo[keep], RY[keep].astype(float)

    # The outcome and conditioning bases are standardized on the respondents.
    resp = keep & (RY == 1) & np.isfinite(Yo)
    y_resp = Yo[resp]
    y_mean = float(np.mean(y_resp))
    y_std = safe_std(y_resp)
    W_resp = W[resp]
    w_mean = float(np.mean(W_resp))
    w_std = safe_std(W_resp)

    J_eff = y_basis_dim(design.ytype, hp.J)

    if wtype == "cont":
        # One global tensor-product system, evaluated at the non-respondents.
        eval_mask = (Rk == 0.0) & np.isfinite(Wk) & np.isfinite(Zk)
        We, Ze = Wk[eval_mask], Zk[eval_mask]
        den0, numH = moments_tensor(Wk, Zk, Yk, Rk, We, Ze, ztype, design.ytype, hp, y_mean, y_std)
        G = hermite_vander((We - w_mean) / max(w_std, 1e-8), hp.J_w - 1)
        A = (G[:, :, None] * numH[:, None, :]).reshape(We.size, hp.J_w * J_eff)
        good = np.isfinite(den0) & np.isfinite(A).all(axis=1)
        Lam = lambda_matrix_tensor(hp.J_w, J_eff)
        theta = solve_compact_ls(A[good], den0[good], Lam, hp.B)
        return Step2Model(hp=hp, y_mean=y_mean, y_std=y_std, w_mean=w_mean, w_std=w_std,
                          theta=theta.reshape(hp.J_w, J_eff),
                          rel_resid_norm=_rel_resid_norm(A[good], den0[good], theta))

    # Discrete W: one system per stratum, with one equation per evaluation point of the
    # shadow variable. The strata are combined by the worst relative residual.
    beta_by_w = {}
    beta_raw_by_w = {}
    resids = []
    w_id = Wk.astype(int)
    for wid in (0, 1):
        m_w = w_id == wid
        z_eval = Zk[m_w & (Rk == 0.0) & np.isfinite(Zk)]
        if ztype == "bin" and (z_eval.size < 10 or np.unique(z_eval).size < 2):
            z_eval = np.array([0.0, 1.0])

        p_nonresp, p_resp, H = components_for_stratum(
            Zk, Yk, Rk, m_w, ztype, design.ytype, z_eval, hp, y_mean, y_std)
        A = p_resp.reshape(-1, 1) * H
        b = p_nonresp.reshape(-1)

        if design.ytype == "bin":
            beta, beta_raw = solve_nonneg_ls(A, b)
        else:
            Lam = lambda_matrix_1d(A.shape[1])
            beta = solve_compact_ls(A, b, Lam, hp.B)
            beta_raw = beta.copy()
        beta_by_w[wid] = beta
        beta_raw_by_w[wid] = beta_raw
        resids.append(_rel_resid_norm(A, b, beta))

    return Step2Model(hp=hp, y_mean=y_mean, y_std=y_std, w_mean=w_mean, w_std=w_std,
                      beta_by_w=beta_by_w, beta_raw_by_w=beta_raw_by_w,
                      rel_resid_norm=float(np.nanmax(resids)))


def complete_case_weights(model, data, design, unconstrained=False):
    """The weight each complete case receives in the outcome regression of Section 4.1.
    The unconstrained option drops the non-negativity constraint and is used only for the
    diagnostics."""
    Xo, To, Yo = data["X_obs"], data["T_obs"], data["Y_obs"]
    cc = ((data["RX"] == 1) & (data["RT"] == 1) & (data["RY"] == 1)
          & np.isfinite(Xo) & np.isfinite(To) & np.isfinite(Yo))
    w_all = np.full_like(Yo, np.nan, float)

    W = Xo if design.dag == "A2" else To
    Wc, Yc = W[cc], Yo[cc]
    J_eff = y_basis_dim(design.ytype, model.hp.J)

    if model.theta is not None:
        G = hermite_vander((Wc - model.w_mean) / max(model.w_std, 1e-8), model.hp.J_w - 1)
        H = y_columns(Yc, J_eff, design.ytype, model.y_mean, model.y_std)
        zeta = np.sum((G @ model.theta) * H, axis=1)
    else:
        betas = model.beta_raw_by_w if unconstrained else model.beta_by_w
        w_id = Wc.astype(int)
        zeta = np.full(Yc.size, np.nan)
        if design.ytype == "bin":
            y_id = finite_y_codes(Yc)
            for wid, beta in betas.items():
                m = w_id == int(wid)
                zeta[m] = np.asarray(beta, float)[y_id[m]]
        else:
            H = y_columns(Yc, J_eff, design.ytype, model.y_mean, model.y_std)
            for wid, beta in betas.items():
                m = w_id == int(wid)
                zeta[m] = H[m] @ beta

    w_all[cc] = 1.0 + zeta
    return w_all, cc


def project_weights(w_raw, cc):
    """The projection of Section 4.1, which returns weights of at least one."""
    w = np.asarray(w_raw, float).copy()
    cc = np.asarray(cc, bool)
    wc = w[cc]
    w[cc] = np.maximum(np.where(np.isfinite(wc) & (wc > 0), wc, 1.0), 1.0)
    return w


def weight_diagnostics(w_raw, w_proj, cc):
    """The 99th percentile of the final weights, and the percentage of raw complete-case
    weights that are nonfinite or below one before the non-negativity projection."""
    raw = np.asarray(w_raw, float)[np.asarray(cc, bool)]
    proj = np.asarray(w_proj, float)[np.asarray(cc, bool)]
    return {
        "weight_q99": float(np.quantile(proj, 0.99)),
        "raw_oob_frac": float(np.mean(~np.isfinite(raw) | (raw < 1.0))),
    }


# Second stage: the CATE

def cate_from_data(X, T, Y, w, design, lam_outcome):
    """Second stage of Section 4.1: regress Y on (T, X) among complete cases with the
    weights w, then difference the fit at design.x_ref to obtain the CATE. The regression is
    a weighted cell mean when T and X are both discrete, and a smoothed fit at level
    lam_outcome otherwise."""
    X, T, Y, w = (np.asarray(v, float) for v in (X, T, Y, w))
    m = np.isfinite(X) & np.isfinite(T) & np.isfinite(Y) & np.isfinite(w) & (w > 0)
    X, T, Y, w = X[m], T[m], Y[m], w[m]

    xtype, ttype = design.xtype, design.ttype
    x_ref = float(design.x_ref)

    if design.ytype == "bin":
        yb = (Y > 0.5).astype(float)
        if xtype == "bin" and ttype == "bin":
            sel1 = (X == x_ref) & (T == T1)
            sel0 = (X == x_ref) & (T == T0)
            return _weighted_mean(yb[sel1], w[sel1]) - _weighted_mean(yb[sel0], w[sel0])

        bw_mult = float(max(lam_outcome, 1e-8))
        if xtype == "bin" and ttype == "cont":
            sel = X == x_ref
            bw_t = bw_mult * silverman_bw(T[sel])
            return (local_logistic_1d(T[sel], yb[sel], w[sel], T1, bw_t)
                    - local_logistic_1d(T[sel], yb[sel], w[sel], T0, bw_t))
        if xtype == "cont" and ttype == "bin":
            out = {}
            for tv in (T0, T1):
                sel = T == tv
                bw_x = bw_mult * silverman_bw(X[sel])
                out[tv] = local_logistic_1d(X[sel], yb[sel], w[sel], x_ref, bw_x)
            return out[T1] - out[T0]
        bw_x = bw_mult * silverman_bw(X)
        bw_t = bw_mult * silverman_bw(T)
        return (local_logistic_2d(X, T, yb, w, x_ref, T1, bw_x, bw_t)
                - local_logistic_2d(X, T, yb, w, x_ref, T0, bw_x, bw_t))

    if xtype == "bin" and ttype == "bin":
        sel1 = (X == x_ref) & (T == T1)
        sel0 = (X == x_ref) & (T == T0)
        return _weighted_mean(Y[sel1], w[sel1]) - _weighted_mean(Y[sel0], w[sel0])
    if xtype == "bin" and ttype == "cont":
        sel = X == x_ref
        s_val = float(lam_outcome * np.sum(w[sel]) * np.var(Y[sel]))
        sp = fit_spline_1d(T[sel], Y[sel], w[sel], s_val)
        return float(sp(T1) - sp(T0))
    if xtype == "cont" and ttype == "bin":
        out = {}
        for tv in (T0, T1):
            sel = T == tv
            s_val = float(lam_outcome * np.sum(w[sel]) * np.var(Y[sel]))
            sp = fit_spline_1d(X[sel], Y[sel], w[sel], s_val)
            out[tv] = float(sp(x_ref))
        return out[T1] - out[T0]

    s_val = float(lam_outcome * np.sum(w) * np.var(Y))
    sp2 = SmoothBivariateSpline(X, T, Y, w=np.sqrt(w), s=s_val)
    return float(sp2(x_ref, T1)[0, 0] - sp2(x_ref, T0)[0, 0])
