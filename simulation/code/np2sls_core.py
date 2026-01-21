"""NP2SLS simulation core used by run_np2sls.py."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import SmoothBivariateSpline, UnivariateSpline


PROB_CLIP_EPS = 1e-4


def expit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, float), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def weighted_mean(y: np.ndarray, w: np.ndarray) -> float:
    w = np.asarray(w, float)
    y = np.asarray(y, float)
    s = float(np.sum(w))
    return float(np.sum(w * y) / s) if s > 0 else float("nan")


def safe_std(x: np.ndarray) -> float:
    s = float(np.std(np.asarray(x, float)))
    return s if s > 1e-8 else 1.0


def silverman_bw(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    n = x.size
    if n <= 1:
        return 1.0
    return 1.06 * safe_std(x) * (n ** (-1.0 / 5.0))


def gaussian(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, float)
    return np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)


def kde_1d(z: np.ndarray, grid: np.ndarray, bw: float) -> np.ndarray:
    z = np.asarray(z, float).reshape(-1)
    grid = np.asarray(grid, float).reshape(-1)
    h = float(max(bw, 1e-6))
    u = (grid[:, None] - z[None, :]) / h
    return np.mean(gaussian(u), axis=1) / h


def local_linear_1d(x: np.ndarray, Y: np.ndarray, x_eval: np.ndarray, bw: float) -> np.ndarray:
    x = np.asarray(x, float).reshape(-1)
    x_eval = np.asarray(x_eval, float).reshape(-1)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    bw = float(max(bw, 1e-8))
    m, p = x_eval.size, Y.shape[1]
    out = np.empty((m, p), float)
    mu = np.nanmean(Y, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)

    for i, x0 in enumerate(x_eval):
        dx = x - x0
        u = dx / bw
        w = np.exp(-0.5 * u * u)
        S0 = float(np.sum(w))
        if S0 <= 1e-10:
            out[i] = mu
            continue
        S1 = float(np.sum(w * dx))
        S2 = float(np.sum(w * dx * dx))
        den = S0 * S2 - S1 * S1
        if abs(den) <= 1e-10:
            out[i] = (w[:, None] * Y).sum(axis=0) / max(S0, 1e-10)
            continue
        T0 = (w[:, None] * Y).sum(axis=0)
        T1 = (w[:, None] * (dx[:, None] * Y)).sum(axis=0)
        out[i] = (S2 * T0 - S1 * T1) / den

    return out


def hermite_vander(u: np.ndarray, deg: int) -> np.ndarray:
    u = np.asarray(u, float).reshape(-1)
    env = np.exp(-(u ** 2))
    H = np.empty((u.size, deg + 1), float)
    H[:, 0] = env
    for k in range(1, deg + 1):
        H[:, k] = H[:, k - 1] * u
    return H


def y_basis(y: np.ndarray, J: int, ytype: str, y_mean: float, y_std: float) -> np.ndarray:
    y = np.asarray(y, float)
    if ytype == "bin":
        yb = (np.where(np.isfinite(y), y, 0.0) > 0.5).astype(float)
        return np.column_stack([1.0 - yb, yb])

    if not np.isfinite(y_mean):
        y_mean = float(np.nanmean(y))
    if (not np.isfinite(y_std)) or y_std < 1e-8:
        y_std = safe_std(y[np.isfinite(y)])
    y_f = np.where(np.isfinite(y), y, y_mean)
    ytil = (y_f - y_mean) / max(y_std, 1e-8)
    return hermite_vander(ytil, int(J) - 1)


def _poly_deriv_asc(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, float).reshape(-1)
    if c.size <= 1:
        return np.array([0.0])
    return np.array([k * c[k] for k in range(1, c.size)], float)


def _poly_mul_u_asc(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, float).reshape(-1)
    return np.concatenate(([0.0], c))


def _envelope_poly_coeff(k: int, deriv: int) -> np.ndarray:
    c = np.zeros(k + 1, float)
    c[k] = 1.0
    for _ in range(int(deriv)):
        dc = _poly_deriv_asc(c)
        L = c.size + 1
        dc = np.pad(dc, (0, max(0, L - dc.size)))
        uc = np.pad(_poly_mul_u_asc(c), (0, max(0, L - (c.size + 1))))
        c = dc - 2.0 * uc
        while c.size > 1 and abs(c[-1]) < 1e-14:
            c = c[:-1]
    return c


@lru_cache(maxsize=512)
def _envelope_deriv_coeffs(deg: int, deriv: int) -> Tuple[Tuple[float, ...], ...]:
    return tuple(tuple(_envelope_poly_coeff(k, deriv)) for k in range(int(deg) + 1))


def envelope_deriv_vander(u: np.ndarray, deg: int, deriv: int) -> np.ndarray:
    u = np.asarray(u, float).reshape(-1)
    coeffs = _envelope_deriv_coeffs(int(deg), int(deriv))
    P = np.column_stack([np.polynomial.polynomial.polyval(u, np.asarray(c)) for c in coeffs])
    return np.exp(-(u ** 2))[:, None] * P


@lru_cache(maxsize=256)
def lambda_matrix_1d(J: int, order: int = 2, quad_L: float = 8.0, quad_n: int = 401, delta0: float = 2.0, ridge: float = 1e-10) -> np.ndarray:
    J = int(J)
    x, w = np.polynomial.legendre.leggauss(int(quad_n))
    u = float(quad_L) * x
    wt = float(quad_L) * w * (1.0 + u * u) ** float(delta0)
    Lam = np.zeros((J, J), float)
    deg = J - 1
    for d in range(int(order) + 1):
        D = envelope_deriv_vander(u, deg, d)
        Lam += D.T @ (wt[:, None] * D)
    Lam = 0.5 * (Lam + Lam.T)
    tr = float(np.trace(Lam))
    Lam += float(ridge) * ((tr / J) if (np.isfinite(tr) and tr > 0) else 1.0) * np.eye(J)
    return Lam


@lru_cache(maxsize=256)
def lambda_matrix_tensor(J_w: int, J_y: int, order: int = 2, quad_L: float = 8.0, quad_n: int = 121, delta0: float = 2.0, ridge: float = 1e-10) -> np.ndarray:
    J_w, J_y = int(J_w), int(J_y)
    x, w = np.polynomial.legendre.leggauss(int(quad_n))
    u1 = float(quad_L) * x
    u2 = float(quad_L) * x
    w1 = float(quad_L) * w
    w2 = float(quad_L) * w
    W = (w1[:, None] * w2[None, :]) * (1.0 + u1[:, None] ** 2 + u2[None, :] ** 2) ** float(delta0)
    wt = W.reshape(-1)

    D1 = [envelope_deriv_vander(u1, J_w - 1, d) for d in range(int(order) + 1)]
    D2 = [envelope_deriv_vander(u2, J_y - 1, d) for d in range(int(order) + 1)]

    P = J_w * J_y
    Lam = np.zeros((P, P), float)
    for d1 in range(int(order) + 1):
        for d2 in range(int(order) + 1 - d1):
            V = (D1[d1][:, None, :, None] * D2[d2][None, :, None, :]).reshape(u1.size * u2.size, P)
            Lam += V.T @ (wt[:, None] * V)
    Lam = 0.5 * (Lam + Lam.T)
    tr = float(np.trace(Lam))
    Lam += float(ridge) * ((tr / P) if (np.isfinite(tr) and tr > 0) else 1.0) * np.eye(P)
    return Lam


def _quad(beta: np.ndarray, Lam: np.ndarray) -> float:
    beta = np.asarray(beta, float).reshape(-1)
    return float(beta.T @ (Lam @ beta))


def solve_constrained_ls(A: np.ndarray, b: np.ndarray, Lam: np.ndarray, B: float) -> np.ndarray:
    A = np.asarray(A, float)
    b = np.asarray(b, float).reshape(-1)
    Lam = np.asarray(Lam, float)
    p = A.shape[1]

    good = np.isfinite(A).all(axis=1) & np.isfinite(b)
    A, b = A[good], b[good]
    if A.shape[0] < 2:
        return np.full(p, np.nan)

    beta0 = np.linalg.lstsq(A, b, rcond=None)[0]
    if not np.isfinite(beta0).all():
        return np.full(p, np.nan)

    B = float(max(B, 0.0))
    if _quad(beta0, Lam) <= B + 1e-10:
        return beta0
    if B <= 1e-14:
        return np.zeros(p)

    AtA = A.T @ A + 1e-12 * np.eye(p)
    Atb = A.T @ b

    def beta_for(lam: float) -> np.ndarray:
        return np.linalg.solve(AtA + float(lam) * Lam, Atb)

    lam_lo, lam_hi = 0.0, 1e-8
    beta_hi = beta_for(lam_hi)
    while _quad(beta_hi, Lam) > B and lam_hi < 1e16:
        lam_hi *= 2.0
        beta_hi = beta_for(lam_hi)

    for _ in range(80):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        beta_mid = beta_for(lam_mid)
        if _quad(beta_mid, Lam) > B:
            lam_lo = lam_mid
        else:
            lam_hi, beta_hi = lam_mid, beta_mid

    return beta_hi


@dataclass(frozen=True)
class Design:
    dag: str
    xtype: str
    ttype: str
    ytype: str
    x_ref_bin: float = 1.0
    x_ref_cont: float = 0.0
    t0: float = 0.0
    t1: float = 1.0


@dataclass
class Step2HP:
    J: int
    B: float
    bw_mult: float
    lam_spline_h: float = 0.0
    J_w: int = 1
    pi_min: float = 1e-3
    penalty_order: int = 2
    bin_z_eval: str = "uniform"
    bin_h_method: str = "local_linear"
    wproj_wmin: Optional[float] = None


@dataclass
class OutcomeHP:
    lam_outcome: float


@dataclass
class HyperParams:
    step2: Step2HP
    outcome: OutcomeHP


@dataclass
class Step2Model:
    hp: Step2HP
    y_mean: float
    y_std: float
    w_mean: float
    w_std: float
    theta: Optional[np.ndarray] = None
    beta_by_w: Optional[Dict[int, np.ndarray]] = None
    whiten: bool = False
    u_mu: Optional[np.ndarray] = None
    u_L: Optional[np.ndarray] = None


def inv_sqrt_cov_2d(S: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    S = 0.5 * (np.asarray(S, float) + np.asarray(S, float).T)
    vals, vecs = np.linalg.eigh(S)
    vals = np.maximum(vals, float(ridge))
    return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T


def fit_spline_1d(x: np.ndarray, y: np.ndarray, w: Optional[np.ndarray], s: float) -> Optional[UnivariateSpline]:
    x = np.asarray(x, float).reshape(-1)
    y = np.asarray(y, float).reshape(-1)
    if w is None:
        w = np.ones_like(x)
    else:
        w = np.asarray(w, float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[mask], y[mask], w[mask]
    if x.size < 12:
        return None

    order = np.argsort(x)
    x, y, w = x[order], y[order], w[order]
    xu, inv = np.unique(x, return_inverse=True)
    if xu.size < 6:
        return None
    w_sum = np.bincount(inv, weights=w)
    y_bar = np.bincount(inv, weights=w * y) / np.maximum(w_sum, 1e-300)
    w_spl = np.sqrt(np.maximum(w_sum, 0.0))

    try:
        return UnivariateSpline(xu, y_bar, w=w_spl, s=float(max(s, 0.0)))
    except Exception:
        return None


def _weighted_binom_mean(y: np.ndarray, w: np.ndarray) -> float:
    y = np.asarray(y, float).reshape(-1)
    w = np.asarray(w, float).reshape(-1)
    s = float(np.sum(w))
    return float(np.sum(w * y) / s) if (s > 0 and np.isfinite(s)) else float("nan")


def fit_weighted_logit_irls(X: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 1e-6, max_iter: int = 50) -> Optional[np.ndarray]:
    X = np.asarray(X, float)
    y = np.asarray(y, float).reshape(-1)
    w = np.asarray(w, float).reshape(-1)
    good = np.isfinite(X).all(axis=1) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    X, y, w = X[good], y[good], w[good]
    n, p = X.shape
    if n < p + 5:
        return None

    m = _weighted_binom_mean(y, w)
    if not np.isfinite(m):
        return None
    eps = 1e-6
    m = float(np.clip(m, eps, 1.0 - eps))
    beta = np.zeros(p)
    beta[0] = math.log(m / (1.0 - m))
    I = np.eye(p)

    for _ in range(int(max_iter)):
        eta = X @ beta
        p_hat = np.clip(expit(eta), eps, 1.0 - eps)
        v = p_hat * (1.0 - p_hat)
        W = w * v
        if float(np.max(W)) <= 1e-14:
            return beta
        z = eta + (y - p_hat) / np.maximum(v, eps)
        XT_W = X.T * W[None, :]
        H = XT_W @ X + float(ridge) * I
        g = XT_W @ z
        try:
            beta_new = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            beta_new = np.linalg.lstsq(H, g, rcond=None)[0]
        if not np.isfinite(beta_new).all():
            return None
        if float(np.max(np.abs(beta_new - beta))) < 1e-8:
            return beta_new
        beta = beta_new
    return beta


def local_logistic_1d(x: np.ndarray, y: np.ndarray, w: np.ndarray, x0: float, bw: float) -> float:
    x = np.asarray(x, float).reshape(-1)
    y = np.asarray(y, float).reshape(-1)
    w = np.asarray(w, float).reshape(-1)
    bw = float(max(bw, 1e-8))
    u = (x - float(x0)) / bw
    ww = w * np.exp(-0.5 * u * u)
    if float(np.sum(ww)) <= 0:
        return float("nan")
    beta = fit_weighted_logit_irls(np.column_stack([np.ones_like(u), u]), y, ww)
    if beta is None:
        return float(_weighted_binom_mean(y, ww))
    return float(expit(np.array([beta[0]]))[0])


def local_logistic_2d(x: np.ndarray, t: np.ndarray, y: np.ndarray, w: np.ndarray, x0: float, t0: float, bw_x: float, bw_t: float) -> float:
    x = np.asarray(x, float).reshape(-1)
    t = np.asarray(t, float).reshape(-1)
    y = np.asarray(y, float).reshape(-1)
    w = np.asarray(w, float).reshape(-1)
    bw_x = float(max(bw_x, 1e-8))
    bw_t = float(max(bw_t, 1e-8))
    ux = (x - float(x0)) / bw_x
    ut = (t - float(t0)) / bw_t
    ww = w * np.exp(-0.5 * (ux * ux + ut * ut))
    if float(np.sum(ww)) <= 0:
        return float("nan")
    beta = fit_weighted_logit_irls(np.column_stack([np.ones_like(ux), ux, ut]), y, ww)
    if beta is None:
        return float(_weighted_binom_mean(y, ww))
    return float(expit(np.array([beta[0]]))[0])


def estimate_components_for_w(
    Z: np.ndarray,
    Y: np.ndarray,
    R: np.ndarray,
    w_mask: np.ndarray,
    ztype: str,
    ytype: str,
    z_grid: np.ndarray,
    hp: Step2HP,
    y_mean: float,
    y_std: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Z = np.asarray(Z, float)
    Y = np.asarray(Y, float)
    R = np.asarray(R, float)
    m = np.asarray(w_mask, bool)

    Zw, Yw, Rw = Z[m], Y[m], R[m]
    J_eff = 2 if ytype == "bin" else int(hp.J)
    z_grid = np.asarray(z_grid, float).reshape(-1)

    resp = (Rw == 1) & np.isfinite(Yw)
    if np.sum(resp) >= 5:
        H_uncond = np.mean(y_basis(Yw[resp], J_eff, ytype, y_mean, y_std), axis=0)
    else:
        H_uncond = np.zeros(J_eff)
        H_uncond[0] = 1.0

    if ztype == "bin":
        z_vals = np.array([0.0, 1.0])
        pt10_01 = np.array([np.mean((Rw == 0) & (Zw == z)) for z in z_vals], float)
        pt11_01 = np.array([np.mean((Rw == 1) & (Zw == z)) for z in z_vals], float)
        H_01 = np.tile(H_uncond, (2, 1))
        for i, z in enumerate(z_vals):
            rr = (Rw == 1) & (Zw == z) & np.isfinite(Yw)
            if np.sum(rr) < 5:
                continue
            if ytype == "bin":
                p = float(np.mean((Yw[rr] > 0.5).astype(float)))
                p = float(np.clip(p, PROB_CLIP_EPS, 1 - PROB_CLIP_EPS))
                H_01[i] = [1 - p, p]
            else:
                H_01[i] = np.mean(y_basis(Yw[rr], J_eff, ytype, y_mean, y_std), axis=0)

        if z_grid.size == 2 and np.all(np.isin(z_grid, [0.0, 1.0])) and np.unique(z_grid).size == 2:
            return pt10_01, pt11_01, H_01

        z_id = (z_grid > 0.5).astype(int)
        return pt10_01[z_id], pt11_01[z_id], H_01[z_id]

    p0 = float(np.mean(Rw == 0))
    p1 = float(np.mean(Rw == 1))
    hz = silverman_bw(Zw[np.isfinite(Zw)]) * float(hp.bw_mult)
    Z0 = Zw[Rw == 0]
    Z1 = Zw[Rw == 1]
    f0 = kde_1d(Z0, z_grid, hz) if Z0.size else np.full_like(z_grid, np.nan)
    f1 = kde_1d(Z1, z_grid, hz) if Z1.size else np.full_like(z_grid, np.nan)
    pt10, pt11 = p0 * f0, p1 * f1

    H = np.tile(H_uncond, (z_grid.size, 1))
    Zr = Zw[resp]
    Yr = Yw[resp]

    if Zr.size >= 10:
        if ytype == "bin":
            yb = (Yr > 0.5).astype(float)
            m_y = None
            if hp.lam_spline_h > 0:
                sp = fit_spline_1d(Zr, yb, None, hp.lam_spline_h * Zr.size * max(float(np.var(yb)), 1e-8))
                if sp is not None:
                    m_y = sp(z_grid)
            if m_y is None:
                if hp.bin_h_method.lower().strip() in {"local_logit", "logit"}:
                    m_y = np.array([local_logistic_1d(Zr, yb, np.ones_like(yb), z0, max(hz, 1e-8)) for z0 in z_grid])
                else:
                    m_y = local_linear_1d(Zr, yb, z_grid, max(hz, 1e-8))[:, 0]
            m_y = np.where(np.isfinite(m_y), m_y, float(np.mean(yb)))
            m_y = np.clip(m_y, PROB_CLIP_EPS, 1 - PROB_CLIP_EPS)
            H[:, 0], H[:, 1] = 1 - m_y, m_y
        else:
            Hraw = y_basis(Yr, J_eff, ytype, y_mean, y_std)
            if hp.lam_spline_h > 0:
                for j in range(J_eff):
                    sp = fit_spline_1d(Zr, Hraw[:, j], None, hp.lam_spline_h * Zr.size * float(np.var(Hraw[:, j])))
                    H[:, j] = sp(z_grid) if sp is not None else local_linear_1d(Zr, Hraw[:, j], z_grid, max(hz, 1e-8))[:, 0]
            else:
                H[:] = local_linear_1d(Zr, Hraw, z_grid, max(hz, 1e-8))
            bad = ~np.isfinite(H)
            H[bad] = np.take(H_uncond, np.where(bad)[1])

    return pt10, pt11, H


def solve_beta(pt10: np.ndarray, pt11: np.ndarray, H: np.ndarray, hp: Step2HP, ytype: str) -> np.ndarray:
    pt10 = np.asarray(pt10, float).reshape(-1)
    pt11 = np.asarray(pt11, float).reshape(-1)
    H = np.asarray(H, float)
    A = pt11[:, None] * H
    Lam = np.eye(A.shape[1]) if ytype == "bin" else lambda_matrix_1d(A.shape[1], order=int(hp.penalty_order))
    return solve_constrained_ls(A, pt10, Lam, float(hp.B))


def moments_tensor(
    W: np.ndarray,
    Z: np.ndarray,
    Y: np.ndarray,
    R: np.ndarray,
    w_eval: np.ndarray,
    z_eval: np.ndarray,
    ztype: str,
    ytype: str,
    hp: Step2HP,
    y_mean: float,
    y_std: float,
    block: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    W = np.asarray(W, float).reshape(-1)
    Z = np.asarray(Z, float).reshape(-1)
    Y = np.asarray(Y, float).reshape(-1)
    R = np.asarray(R, float).reshape(-1)
    w_eval = np.asarray(w_eval, float).reshape(-1)
    z_eval = np.asarray(z_eval, float).reshape(-1)

    J_eff = 2 if ytype == "bin" else int(hp.J)
    den0 = np.full(w_eval.size, np.nan)
    den1 = np.full(w_eval.size, np.nan)
    numH = np.full((w_eval.size, J_eff), np.nan)

    hw = max(silverman_bw(W[np.isfinite(W)]) * hp.bw_mult, 1e-8)
    hz = None if ztype == "bin" else max(silverman_bw(Z[np.isfinite(Z)]) * hp.bw_mult, 1e-8)

    PhiY = np.zeros((W.size, J_eff), float)
    resp = (R == 1.0) & np.isfinite(Y)
    if np.any(resp):
        PhiY[resp] = y_basis(Y[resp], J_eff, ytype, y_mean, y_std)

    s1 = np.where(np.isfinite(R), R, 0.0)
    s0 = 1.0 - s1

    idx = np.where(np.isfinite(w_eval) & np.isfinite(z_eval))[0]
    for start in range(0, idx.size, int(block)):
        ii = idx[start : start + int(block)]
        wb, zb = w_eval[ii], z_eval[ii]
        Kw = gaussian((wb[:, None] - W[None, :]) / hw) / hw
        if ztype == "bin":
            Kz = (zb[:, None] == Z[None, :]).astype(float)
        else:
            Kz = gaussian((zb[:, None] - Z[None, :]) / float(hz)) / float(hz)
        K2 = Kw * Kz
        den0[ii] = (K2 @ s0) / max(W.size, 1)
        den1[ii] = (K2 @ s1) / max(W.size, 1)
        numH[ii] = (K2 @ PhiY) / max(W.size, 1)

    return den0, numH, den1


def moments_tensor_whiten(
    W: np.ndarray,
    Z: np.ndarray,
    Y: np.ndarray,
    R: np.ndarray,
    w_eval: np.ndarray,
    z_eval: np.ndarray,
    ztype: str,
    hp: Step2HP,
    mu: np.ndarray,
    L: np.ndarray,
    block: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    W = np.asarray(W, float).reshape(-1)
    Z = np.asarray(Z, float).reshape(-1)
    Y = np.asarray(Y, float).reshape(-1)
    R = np.asarray(R, float).reshape(-1)
    w_eval = np.asarray(w_eval, float).reshape(-1)
    z_eval = np.asarray(z_eval, float).reshape(-1)

    J_w, J_y = int(max(1, hp.J_w)), int(max(1, hp.J))
    P = J_w * J_y
    den0 = np.full(w_eval.size, np.nan)
    den1 = np.full(w_eval.size, np.nan)
    M = np.full((w_eval.size, P), np.nan)

    hw = max(silverman_bw(W[np.isfinite(W)]) * hp.bw_mult, 1e-8)
    hz = None if ztype == "bin" else max(silverman_bw(Z[np.isfinite(Z)]) * hp.bw_mult, 1e-8)

    Yf = np.where(np.isfinite(Y), Y, float(mu[1]))
    cy = (Yf - float(mu[1])).reshape(1, -1)
    Rf = np.where(np.isfinite(R), R, 0.0).reshape(1, -1)
    s1 = Rf.reshape(-1)
    s0 = (1.0 - Rf).reshape(-1)

    idx = np.where(np.isfinite(w_eval) & np.isfinite(z_eval))[0]
    for start in range(0, idx.size, int(block)):
        ii = idx[start : start + int(block)]
        wb, zb = w_eval[ii], z_eval[ii]
        Kw = gaussian((wb[:, None] - W[None, :]) / hw) / hw
        if ztype == "bin":
            Kz = (zb[:, None] == Z[None, :]).astype(float)
        else:
            Kz = gaussian((zb[:, None] - Z[None, :]) / float(hz)) / float(hz)
        K2 = Kw * Kz
        den0[ii] = (K2 @ s0) / max(W.size, 1)
        den1[ii] = (K2 @ s1) / max(W.size, 1)

        cw = (wb - float(mu[0])).reshape(-1, 1)
        u1 = L[0, 0] * cw + L[0, 1] * cy
        u2 = L[1, 0] * cw + L[1, 1] * cy

        env1, env2 = np.exp(-(u1 ** 2)), np.exp(-(u2 ** 2))
        U1 = np.empty((wb.size, W.size, J_w), float)
        U2 = np.empty((wb.size, W.size, J_y), float)
        U1[:, :, 0] = env1
        for k in range(1, J_w):
            U1[:, :, k] = U1[:, :, k - 1] * u1
        U2[:, :, 0] = env2
        for j in range(1, J_y):
            U2[:, :, j] = U2[:, :, j - 1] * u2

        Wt = (K2 * Rf) / max(W.size, 1)
        Mblk = np.einsum("bn,bnk,bnj->bkj", Wt, U1, U2, optimize=True)
        M[ii] = Mblk.reshape(wb.size, P)

    return den0, M, den1


def fit_step2_model(data: Dict[str, np.ndarray], design: Design, hp: Step2HP) -> Step2Model:
    Xo, To, Yo = data["X_obs"], data["T_obs"], data["Y_obs"]
    RX, RT, RY = data["RX"], data["RT"], data["RY"]

    if design.dag == "A2":
        W, Z, wtype, ztype = Xo, To, design.xtype, design.ttype
    elif design.dag == "A3":
        W, Z, wtype, ztype = To, Xo, design.ttype, design.xtype
    else:
        raise ValueError("step2 only used for A2/A3")

    I11 = (RX == 1) & (RT == 1) & np.isfinite(W) & np.isfinite(Z)
    W11, Z11, Y11, R11 = W[I11], Z[I11], Yo[I11], RY[I11].astype(float)

    resp = I11 & (RY == 1) & np.isfinite(Yo)
    y_resp = Yo[resp]
    y_mean = float(np.mean(y_resp)) if y_resp.size >= 10 else float(np.nanmean(Yo))
    y_std = safe_std(y_resp if y_resp.size >= 10 else Yo[np.isfinite(Yo)])

    W_resp = W[resp] if np.sum(resp) >= 20 else W11
    w_mean = float(np.mean(W_resp)) if W_resp.size else 0.0
    w_std = safe_std(W_resp) if W_resp.size > 1 else 1.0

    if wtype == "cont":
        eval_mask = (R11 == 0.0) & np.isfinite(W11) & np.isfinite(Z11)
        We, Ze = W11[eval_mask], Z11[eval_mask]

        whiten = (design.ytype == "cont")
        mu = L = None
        if whiten:
            if np.sum(resp) >= 30:
                U = np.column_stack([W[resp], Yo[resp]]).astype(float)
                mu = np.mean(U, axis=0)
                S = np.cov(U.T, bias=False)
                if (not np.isfinite(S).all()) or S.shape != (2, 2):
                    S = np.diag([w_std**2, y_std**2])
            else:
                mu = np.array([w_mean, y_mean], float)
                S = np.diag([w_std**2, y_std**2])
            L = inv_sqrt_cov_2d(S)

        if whiten and mu is not None and L is not None:
            if We.size < 20:
                theta = np.full((hp.J_w, hp.J), np.nan)
            else:
                den0, M, den1 = moments_tensor_whiten(W11, Z11, Y11, R11, We, Ze, ztype, hp, mu, L)
                good = np.isfinite(den0) & np.isfinite(den1) & (den1 > 0) & np.isfinite(M).all(axis=1)
                A, b = M[good], den0[good]
                theta = solve_constrained_ls(A, b, lambda_matrix_tensor(hp.J_w, hp.J, order=hp.penalty_order), hp.B).reshape(hp.J_w, hp.J)
        else:
            J_eff = 2 if design.ytype == "bin" else int(hp.J)
            if We.size < 20:
                theta = np.full((int(hp.J_w), int(J_eff)), np.nan)
            else:
                den0, numH, den1 = moments_tensor(W11, Z11, Y11, R11, We, Ze, ztype, design.ytype, hp, y_mean, y_std)
                wtil = (We - w_mean) / max(w_std, 1e-8)
                G = hermite_vander(wtil, hp.J_w - 1)
                A = (G[:, :, None] * numH[:, None, :]).reshape(We.size, hp.J_w * numH.shape[1])
                good = np.isfinite(den0) & np.isfinite(den1) & np.isfinite(A).all(axis=1)
                theta = solve_constrained_ls(A[good], den0[good], lambda_matrix_tensor(hp.J_w, numH.shape[1], order=hp.penalty_order), hp.B).reshape(hp.J_w, numH.shape[1])

        return Step2Model(hp=hp, y_mean=y_mean, y_std=y_std, w_mean=w_mean, w_std=w_std, theta=theta, beta_by_w=None, whiten=whiten, u_mu=mu, u_L=L)

    beta_by_w: Dict[int, np.ndarray] = {}
    w_id = W11.astype(int)
    for wid in (0, 1):
        m_w = (w_id == wid)
        if ztype == "bin":
            z_eval = np.array([0.0, 1.0])
            if hp.bin_z_eval == "empirical":
                z_tmp = Z11[m_w & (R11 == 0.0) & np.isfinite(Z11)]
                if z_tmp.size >= 10 and np.unique(z_tmp).size >= 2:
                    z_eval = z_tmp
        else:
            z_eval = Z11[m_w & (R11 == 0.0) & np.isfinite(Z11)]

        pt10, pt11, H = estimate_components_for_w(Z11, Y11, R11, m_w, ztype, design.ytype, z_eval, hp, y_mean, y_std)
        beta_by_w[wid] = solve_beta(pt10, pt11, H, hp, design.ytype)

    return Step2Model(hp=hp, y_mean=y_mean, y_std=y_std, w_mean=w_mean, w_std=w_std, theta=None, beta_by_w=beta_by_w)


def compute_weights_raw(model: Step2Model, data: Dict[str, np.ndarray], design: Design) -> Tuple[np.ndarray, np.ndarray]:
    Xo, To, Yo = data["X_obs"], data["T_obs"], data["Y_obs"]
    RX, RT, RY = data["RX"], data["RT"], data["RY"]
    cc = (RX == 1) & (RT == 1) & (RY == 1) & np.isfinite(Xo) & np.isfinite(To) & np.isfinite(Yo)
    w_all = np.full_like(Yo, np.nan, float)
    if not np.any(cc):
        return w_all, cc

    W = Xo if design.dag == "A2" else To
    Wc, Yc = W[cc], Yo[cc]

    if model.theta is not None:
        theta = model.theta
        if model.whiten and model.u_mu is not None and model.u_L is not None and design.ytype == "cont":
            mu, L = model.u_mu.reshape(2), model.u_L.reshape(2, 2)
            u1 = L[0, 0] * (Wc - mu[0]) + L[0, 1] * (Yc - mu[1])
            u2 = L[1, 0] * (Wc - mu[0]) + L[1, 1] * (Yc - mu[1])
            G = hermite_vander(u1, model.hp.J_w - 1)
            H = hermite_vander(u2, model.hp.J - 1)
        else:
            wtil = (Wc - model.w_mean) / max(model.w_std, 1e-8)
            G = hermite_vander(wtil, model.hp.J_w - 1)
            J_eff = 2 if design.ytype == "bin" else model.hp.J
            H = y_basis(Yc, J_eff, design.ytype, model.y_mean, model.y_std)
        zeta = np.sum((G @ theta) * H, axis=1)
    else:
        J_eff = 2 if design.ytype == "bin" else model.hp.J
        H = y_basis(Yc, J_eff, design.ytype, model.y_mean, model.y_std)
        w_id = Wc.astype(int)
        zeta = np.full(Yc.size, np.nan)
        for wid, beta in (model.beta_by_w or {}).items():
            m = w_id == int(wid)
            zeta[m] = H[m] @ beta

    w_all[cc] = 1.0 + zeta
    return w_all, cc


def project_weights(w_raw: np.ndarray, mask: np.ndarray, pi_min: float, wmin: float) -> np.ndarray:
    w_raw = np.asarray(w_raw, float)
    mask = np.asarray(mask, bool)
    w = w_raw.copy()
    wc = w[mask]
    wc = np.where(np.isfinite(wc) & (wc > 0), wc, float(wmin))
    wmax = float(1.0 / max(float(pi_min), 1e-12))
    wc = np.clip(wc, float(wmin), wmax)
    w[mask] = wc
    return w


def cate_from_data(X: np.ndarray, T: np.ndarray, Y: np.ndarray, w: np.ndarray, design: Design, hp: OutcomeHP) -> float:
    X = np.asarray(X, float)
    T = np.asarray(T, float)
    Y = np.asarray(Y, float)
    w = np.asarray(w, float)
    m = np.isfinite(X) & np.isfinite(T) & np.isfinite(Y) & np.isfinite(w) & (w > 0)
    X, T, Y, w = X[m], T[m], Y[m], w[m]
    if X.size < 30:
        return float("nan")

    xtype, ttype = design.xtype, design.ttype
    x_ref = design.x_ref_bin if xtype == "bin" else design.x_ref_cont
    t0, t1 = float(design.t0), float(design.t1)

    if design.ytype == "bin":
        yb = (Y > 0.5).astype(float)
        if xtype == "bin" and ttype == "bin":
            m1 = weighted_mean(yb[(X == x_ref) & (T == 1)], w[(X == x_ref) & (T == 1)])
            m0 = weighted_mean(yb[(X == x_ref) & (T == 0)], w[(X == x_ref) & (T == 0)])
            return m1 - m0
        bw_mult = float(max(hp.lam_outcome, 1e-8))
        if xtype == "bin" and ttype == "cont":
            sel = X == x_ref
            if np.sum(sel) < 50:
                return float("nan")
            bw_t = bw_mult * silverman_bw(T[sel])
            return local_logistic_1d(T[sel], yb[sel], w[sel], t1, bw_t) - local_logistic_1d(T[sel], yb[sel], w[sel], t0, bw_t)
        if xtype == "cont" and ttype == "bin":
            out = {}
            for tv in (0.0, 1.0):
                sel = T == tv
                if np.sum(sel) < 50:
                    return float("nan")
                bw_x = bw_mult * silverman_bw(X[sel])
                out[tv] = local_logistic_1d(X[sel], yb[sel], w[sel], float(x_ref), bw_x)
            return out[1.0] - out[0.0]
        bw_x = bw_mult * silverman_bw(X)
        bw_t = bw_mult * silverman_bw(T)
        return local_logistic_2d(X, T, yb, w, float(x_ref), t1, bw_x, bw_t) - local_logistic_2d(X, T, yb, w, float(x_ref), t0, bw_x, bw_t)

    if xtype == "bin" and ttype == "bin":
        m1 = weighted_mean(Y[(X == x_ref) & (T == 1)], w[(X == x_ref) & (T == 1)])
        m0 = weighted_mean(Y[(X == x_ref) & (T == 0)], w[(X == x_ref) & (T == 0)])
        return m1 - m0
    if xtype == "bin" and ttype == "cont":
        sel = X == x_ref
        s_val = float(hp.lam_outcome * float(np.sum(w[sel])) * float(np.var(Y[sel])))
        sp = fit_spline_1d(T[sel], Y[sel], w[sel], s_val)
        return float(sp(t1) - sp(t0)) if sp is not None else float("nan")
    if xtype == "cont" and ttype == "bin":
        out = {}
        for tv in (0.0, 1.0):
            sel = T == tv
            s_val = float(hp.lam_outcome * float(np.sum(w[sel])) * float(np.var(Y[sel])))
            sp = fit_spline_1d(X[sel], Y[sel], w[sel], s_val)
            if sp is None:
                return float("nan")
            out[tv] = float(sp(float(x_ref)))
        return out[1.0] - out[0.0]

    s_val = float(hp.lam_outcome * float(np.sum(w)) * float(np.var(Y)))
    try:
        sp2 = SmoothBivariateSpline(X, T, Y, w=np.sqrt(w), s=s_val)
        return float(sp2(float(x_ref), t1)[0, 0] - sp2(float(x_ref), t0)[0, 0])
    except Exception:
        return float("nan")


def calibrate_intercept_delta(eta: np.ndarray, target: float = 0.8, lo: float = -30.0, hi: float = 30.0) -> float:
    eta = np.asarray(eta, float)
    lo, hi = float(lo), float(hi)
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        if float(np.mean(sigmoid(eta + mid))) > target:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-7:
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class DGP:
    p_x: float = 0.5
    mu_x: float = 0.2
    sigma_x: float = 1.0
    alpha0_bin: float = -0.3
    alpha0_cont: float = 0.5
    alpha_x: float = 0.9
    sigma_t: float = 1.0
    beta0_bin: float = -0.4
    beta0_cont: float = -0.3
    beta_t_bin: float = 0.0
    beta_t_cont: float = 0.0
    beta_x_bin: float = 0.9
    beta_x_cont: float = 0.8
    beta_tx_bin: float = 0.0
    beta_tx_cont: float = 0.0
    sigma_y: float = 1.0
    gamma0_bin: float = 1.0
    gamma0_cont: float = 0.6
    gamma_x_bin: float = 0.3
    gamma_x_cont: float = -0.5
    gamma_t_bin: float = -0.2
    gamma_t_cont: float = 0.3
    eta0_bin: float = 0.9
    eta0_cont: float = 0.2
    eta_x_bin: float = 0.2
    eta_x_cont: float = -0.3
    eta_t_bin: float = 0.2
    eta_t_cont: float = -0.2
    eta_r: float = 0.25
    phi0_bin: float = 0.3
    phi0_cont: float = 0.3
    phi_x_bin: float = -0.4
    phi_x_cont: float = -0.2
    phi_t_bin: float = 0.45
    phi_t_cont: float = -0.2
    phi_y_bin: float = 1.1
    phi_y_cont: float = -0.9
    phi_rx: float = 0.2
    phi_rt: float = 0.2
    target_obs: float = 0.8
    mnar_scale: float = 2.0


def true_cate(design: Design, dgp: DGP) -> float:
    x = design.x_ref_bin if design.xtype == "bin" else design.x_ref_cont
    t0, t1 = float(design.t0), float(design.t1)
    if design.ytype == "cont":
        return (dgp.beta_t_cont + dgp.beta_tx_cont * x) * (t1 - t0)

    def p(t: float) -> float:
        eta = dgp.beta0_bin + dgp.beta_t_bin * t + dgp.beta_x_bin * x + dgp.beta_tx_bin * t * x
        return float(expit(np.array([eta]))[0])

    return p(t1) - p(t0)


def simulate_dataset(design: Design, N: int, seed: int, dgp: DGP) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    xtype, ttype, ytype = design.xtype, design.ttype, design.ytype
    s = float(dgp.mnar_scale)
    target = float(dgp.target_obs)

    if xtype == "bin":
        X = rng.binomial(1, dgp.p_x, size=int(N)).astype(float)
    else:
        X = rng.normal(dgp.mu_x, dgp.sigma_x, size=int(N)).astype(float)

    if ttype == "bin":
        pT = sigmoid(dgp.alpha0_bin + dgp.alpha_x * X)
        T = rng.binomial(1, pT).astype(float)
    else:
        T = rng.normal(dgp.alpha0_cont + dgp.alpha_x * X, dgp.sigma_t, size=int(N)).astype(float)

    if ytype == "bin":
        pY = sigmoid(dgp.beta0_bin + dgp.beta_t_bin * T + dgp.beta_x_bin * X + dgp.beta_tx_bin * T * X)
        Y = rng.binomial(1, pY).astype(float)
    else:
        Y = rng.normal(dgp.beta0_cont + dgp.beta_t_cont * T + dgp.beta_x_cont * X + dgp.beta_tx_cont * T * X, dgp.sigma_y, size=int(N)).astype(float)

    if xtype == "bin":
        eta_rx = dgp.gamma0_bin + s * dgp.gamma_x_bin * X + s * dgp.gamma_t_bin * T
    else:
        eta_rx = dgp.gamma0_cont + s * dgp.gamma_x_cont * X + s * dgp.gamma_t_cont * T
    RX = rng.binomial(1, sigmoid(eta_rx + calibrate_intercept_delta(eta_rx, target))).astype(int)

    if ttype == "bin":
        eta_rt = dgp.eta0_bin + s * dgp.eta_x_bin * X + s * dgp.eta_t_bin * T + s * dgp.eta_r * RX
    else:
        eta_rt = dgp.eta0_cont + s * dgp.eta_x_cont * X + s * dgp.eta_t_cont * T + s * dgp.eta_r * RX
    RT = rng.binomial(1, sigmoid(eta_rt + calibrate_intercept_delta(eta_rt, target))).astype(int)

    if ytype == "bin":
        phi0, px, pt, py = dgp.phi0_bin, dgp.phi_x_bin, dgp.phi_t_bin, dgp.phi_y_bin
    else:
        phi0, px, pt, py = dgp.phi0_cont, dgp.phi_x_cont, dgp.phi_t_cont, dgp.phi_y_cont

    if design.dag == "A1":
        eta_ry = phi0 + s * dgp.phi_rx * RX + s * dgp.phi_rt * RT + s * px * X + s * pt * T
    elif design.dag == "A2":
        eta_ry = phi0 + s * dgp.phi_rx * RX + s * dgp.phi_rt * RT + s * px * X + s * py * Y
    elif design.dag == "A3":
        eta_ry = phi0 + s * dgp.phi_rx * RX + s * dgp.phi_rt * RT + s * pt * T + s * py * Y
    else:
        raise ValueError("dag must be A1/A2/A3")

    RY = rng.binomial(1, sigmoid(eta_ry + calibrate_intercept_delta(eta_ry, target))).astype(int)

    Xo, To, Yo = X.copy(), T.copy(), Y.copy()
    Xo[RX == 0] = np.nan
    To[RT == 0] = np.nan
    Yo[RY == 0] = np.nan

    return {
        "X": X,
        "T": T,
        "Y": Y,
        "X_obs": Xo,
        "T_obs": To,
        "Y_obs": Yo,
        "RX": RX,
        "RT": RT,
        "RY": RY,
    }
