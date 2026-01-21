"""Simulation + baseline estimators used to build grid_pct.pkl and grid_diff.pkl."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from numpy.polynomial.hermite import hermgauss


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def wlogit_fit(
    X: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray] = None,
    reg: float = 1e-6,
    max_iter: int = 60,
    tol: float = 1e-6,
) -> np.ndarray:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    beta = np.zeros(p)
    w_case = np.ones(n) if w is None else np.asarray(w, float)
    ridge = reg * np.eye(p)
    for _ in range(max_iter):
        eta = X @ beta
        p_hat = np.clip(sigmoid(eta), 1e-9, 1.0 - 1e-9)
        W = w_case * (p_hat * (1.0 - p_hat))
        z = eta + (y - p_hat) / (p_hat * (1.0 - p_hat))
        XtWX = X.T @ (X * W[:, None]) + ridge
        XtWz = X.T @ (W * z)
        beta_new = np.linalg.solve(XtWX, XtWz)
        if np.linalg.norm(beta_new - beta) <= tol * (1.0 + np.linalg.norm(beta)):
            beta = beta_new
            break
        beta = beta_new
    return beta


def wols_fit(
    X: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray] = None,
    ridge: float = 1e-10,
) -> np.ndarray:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if w is None:
        XtWX = X.T @ X
        XtWy = X.T @ y
    else:
        w = np.asarray(w, float)
        XtWX = X.T @ (X * w[:, None])
        XtWy = X.T @ (y * w)
    XtWX = XtWX + ridge * np.eye(X.shape[1])
    return np.linalg.solve(XtWX, XtWy)


def w_resid_var(
    X: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
    w: Optional[np.ndarray] = None,
    ddof: int = 0,
) -> float:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta = np.asarray(beta, float)
    r2 = (y - X @ beta) ** 2
    ww = np.ones_like(y) if w is None else np.asarray(w, float)
    sw = float(max(ww.sum(), 1e-12))
    denom = max(sw - ddof, 1.0) if ddof else sw
    return float((ww * r2).sum() / denom)


def design_Y(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    T = np.asarray(T, float)
    X = np.asarray(X, float)
    return np.column_stack([np.ones_like(T), T, X, T * X])


def design_Ry(dag: str, T: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    one = np.ones_like(T, float)
    if dag == "A1":
        return np.column_stack([one, X, T])
    if dag == "A2":
        return np.column_stack([one, X, Y])
    if dag == "A3":
        return np.column_stack([one, T, Y])
    raise ValueError(f"Unknown DAG: {dag}")


def calibrate_delta(eta: np.ndarray, target: float = 0.8) -> float:
    lo, hi = -30.0, 30.0
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        if float(sigmoid(eta + mid).mean()) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def normal_quadrature(mu: float, sd: float, K: int) -> Tuple[np.ndarray, np.ndarray]:
    xi, wi = hermgauss(K)
    y = mu + sd * math.sqrt(2.0) * xi
    w = wi / math.sqrt(math.pi)
    return y, w


@dataclass
class BParams:
    p_x: float = 0.5
    alpha0: float = -0.3
    alpha_x: float = 0.9
    beta0: float = -0.4
    beta_t: float = 0.0
    beta_x: float = 0.9
    beta_tx: float = 0.0
    gamma0: float = 1.0
    gamma_x: float = 0.3
    gamma_t: float = -0.2
    eta0: float = 0.9
    eta_x: float = 0.2
    eta_t: float = 0.2
    eta_r: float = 0.25
    phi0: float = 0.3
    phi_x: float = -0.4
    phi_t: float = 0.45
    phi_y: float = 1.1
    phi_rx: float = 0.2
    phi_rt: float = 0.2


@dataclass
class CParams:
    mu_x: float = 0.2
    sigma_x: float = 1.0
    alpha0: float = 0.5
    alpha_x: float = 0.9
    sigma_t: float = 1.0
    beta0: float = -0.3
    beta_t: float = 0.0
    beta_x: float = 0.8
    beta_tx: float = 0.0
    sigma_y: float = 1.0
    gamma0: float = 0.6
    gamma_x: float = -0.5
    gamma_t: float = 0.3
    eta0: float = 0.2
    eta_x: float = -0.3
    eta_t: float = -0.2
    eta_r: float = 0.25
    phi0: float = 0.3
    phi_x: float = -0.2
    phi_t: float = -0.2
    phi_y: float = -0.9
    phi_rx: float = 0.2
    phi_rt: float = 0.2


def make_params(kind: str) -> Tuple[BParams, CParams]:
    if kind == "alt":
        return (
            BParams(beta_t=1.1, beta_tx=0.5),
            CParams(beta_t=1.0, beta_tx=0.5),
        )
    if kind == "null":
        return (BParams(), CParams())
    raise ValueError("kind must be 'null' or 'alt'")


def simulate_once(
    N: int,
    dag: str,
    xtype: str,
    ttype: str,
    ytype: str,
    rng: np.random.Generator,
    bp: BParams,
    cp: CParams,
    mnar_scale: float = 2.0,
) -> Dict[str, np.ndarray]:
    if xtype == "bin":
        X = rng.binomial(1, bp.p_x, size=N).astype(float)
    else:
        X = rng.normal(cp.mu_x, cp.sigma_x, size=N)

    if ttype == "bin":
        pT = sigmoid(bp.alpha0 + bp.alpha_x * X)
        T = rng.binomial(1, pT).astype(float)
    else:
        T = rng.normal(cp.alpha0 + cp.alpha_x * X, cp.sigma_t, size=N)

    if ytype == "bin":
        pY = sigmoid(bp.beta0 + bp.beta_t * T + bp.beta_x * X + bp.beta_tx * T * X)
        Y = rng.binomial(1, pY).astype(float)
    else:
        Y = rng.normal(cp.beta0 + cp.beta_t * T + cp.beta_x * X + cp.beta_tx * T * X, cp.sigma_y, size=N)

    target = 0.8
    if xtype == "bin":
        eta_rx = bp.gamma0 + mnar_scale * (bp.gamma_x * X + bp.gamma_t * T)
    else:
        eta_rx = cp.gamma0 + mnar_scale * (cp.gamma_x * X + cp.gamma_t * T)
    RX = rng.binomial(1, sigmoid(eta_rx + calibrate_delta(eta_rx, target)), size=N).astype(int)

    if ttype == "bin":
        eta_rt = bp.eta0 + mnar_scale * (bp.eta_x * X + bp.eta_t * T + bp.eta_r * RX)
    else:
        eta_rt = cp.eta0 + mnar_scale * (cp.eta_x * X + cp.eta_t * T + cp.eta_r * RX)
    RT = rng.binomial(1, sigmoid(eta_rt + calibrate_delta(eta_rt, target)), size=N).astype(int)

    if ytype == "bin":
        phi0, px, pt, py, prx, prt = (
            bp.phi0,
            bp.phi_x,
            bp.phi_t,
            bp.phi_y,
            bp.phi_rx,
            bp.phi_rt,
        )
    else:
        phi0, px, pt, py, prx, prt = (
            cp.phi0,
            cp.phi_x,
            cp.phi_t,
            cp.phi_y,
            cp.phi_rx,
            cp.phi_rt,
        )
    if dag == "A1":
        eta_ry = phi0 + mnar_scale * (prx * RX + prt * RT + px * X + pt * T)
    elif dag == "A2":
        eta_ry = phi0 + mnar_scale * (prx * RX + prt * RT + px * X + py * Y)
    else:
        eta_ry = phi0 + mnar_scale * (prx * RX + prt * RT + pt * T + py * Y)
    RY = rng.binomial(1, sigmoid(eta_ry + calibrate_delta(eta_ry, target)), size=N).astype(int)

    X_obs = X.copy(); X_obs[RX == 0] = np.nan
    T_obs = T.copy(); T_obs[RT == 0] = np.nan
    Y_obs = Y.copy(); Y_obs[RY == 0] = np.nan
    return dict(X=X, T=T, Y=Y, RX=RX, RT=RT, RY=RY, X_obs=X_obs, T_obs=T_obs, Y_obs=Y_obs)


def cate_from_beta(ytype: str, beta: np.ndarray, x_ref: float, t0: float, t1: float) -> float:
    b0, bt, bx, btx = map(float, beta[:4])
    if ytype == "bin":
        def p(t: float) -> float:
            return float(sigmoid(b0 + bt * t + bx * x_ref + btx * t * x_ref))
        return p(t1) - p(t0)
    return (t1 - t0) * (bt + btx * x_ref)


def cate_from_xmi(ytype: str, xtype: str, coef: np.ndarray, x_ref: float, t0: float, t1: float) -> float:
    b = np.asarray(coef, float)
    if xtype == "cont":
        r1 = np.array([1.0, t1, x_ref, 0.0, t1 * x_ref])
        r0 = np.array([1.0, t0, x_ref, 0.0, t0 * x_ref])
    else:
        d1 = 1.0 if x_ref >= 0.5 else 0.0
        r1 = np.array([1.0, t1, d1, 0.0, t1 * d1])
        r0 = np.array([1.0, t0, d1, 0.0, t0 * d1])
    eta1 = float(r1 @ b)
    eta0 = float(r0 @ b)
    if ytype == "bin":
        return float(sigmoid(eta1) - sigmoid(eta0))
    return eta1 - eta0


def oracle_beta(ytype: str, T: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xmat = design_Y(T, X)
    return wlogit_fit(Xmat, Y) if ytype == "bin" else wols_fit(Xmat, Y)


def cca_beta(ytype: str, T_obs: np.ndarray, X_obs: np.ndarray, Y_obs: np.ndarray) -> np.ndarray:
    m = np.isfinite(T_obs) & np.isfinite(X_obs) & np.isfinite(Y_obs)
    Xmat = design_Y(T_obs[m], X_obs[m])
    return wlogit_fit(Xmat, Y_obs[m]) if ytype == "bin" else wols_fit(Xmat, Y_obs[m])


def xmi_beta(
    xtype: str,
    ytype: str,
    T_obs: np.ndarray,
    X_obs: np.ndarray,
    Y_obs: np.ndarray,
    RT: np.ndarray,
    RY: np.ndarray,
) -> np.ndarray:
    m = (RT == 1) & (RY == 1)
    Tm, Xm, Ym = T_obs[m], X_obs[m], Y_obs[m]
    Mx = np.isnan(Xm).astype(float)
    if xtype == "cont":
        Ximp = Xm.copy(); Ximp[np.isnan(Ximp)] = 0.0
        Xmat = np.column_stack([np.ones(len(Tm)), Tm, Ximp, Mx, Tm * Ximp])
    else:
        D1 = (np.isfinite(Xm) & (Xm == 1)).astype(float)
        Xmat = np.column_stack([np.ones(len(Tm)), Tm, D1, Mx, Tm * D1])
    return wlogit_fit(Xmat, Ym) if ytype == "bin" else wols_fit(Xmat, Ym)


def _impute_linear(X: np.ndarray, y: np.ndarray, mis: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if not mis.any():
        return y
    obs = ~mis
    theta = wols_fit(X[obs], y[obs])
    s2 = w_resid_var(X[obs], y[obs], theta, ddof=X.shape[1])
    y[mis] = X[mis] @ theta + rng.normal(0.0, math.sqrt(max(s2, 1e-8)), size=int(mis.sum()))
    return y


def _impute_logit(
    X: np.ndarray,
    y: np.ndarray,
    mis: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    if not mis.any():
        return y
    obs = ~mis
    theta = wlogit_fit(X[obs], y[obs])
    p = sigmoid(X[mis] @ theta)
    y[mis] = rng.binomial(1, p).astype(float)
    return y


def mi_beta(
    xtype: str,
    ttype: str,
    ytype: str,
    T_obs: np.ndarray,
    X_obs: np.ndarray,
    Y_obs: np.ndarray,
    *,
    m: int,
    cycles: int,
    rng: np.random.Generator,
    predictors: str,
) -> np.ndarray:
    n = len(X_obs)
    X0 = np.asarray(X_obs, float)
    T0 = np.asarray(T_obs, float)
    Y0 = np.asarray(Y_obs, float)

    def init_fill(v0: np.ndarray, vtype: str) -> np.ndarray:
        v = v0.copy()
        if not np.isnan(v).any():
            return v
        if vtype == "bin":
            p = float(np.clip(np.nanmean(v), 0.001, 1 - 0.001))
            v[np.isnan(v)] = rng.binomial(1, p, size=int(np.isnan(v).sum()))
        else:
            v[np.isnan(v)] = float(np.nanmean(v))
        return v

    betas: List[np.ndarray] = []
    for _ in range(int(m)):
        X = init_fill(X0, xtype)
        T = init_fill(T0, ttype)
        Y = init_fill(Y0, ytype)
        for _ in range(int(max(1, cycles))):
            if np.isnan(X0).any():
                Xd = np.column_stack([np.ones(n), T]) if predictors == "restricted" else np.column_stack([np.ones(n), T, Y])
                X = _impute_logit(Xd, X, np.isnan(X0), rng) if xtype == "bin" else _impute_linear(Xd, X, np.isnan(X0), rng)
            if np.isnan(T0).any():
                Td = np.column_stack([np.ones(n), X]) if predictors == "restricted" else np.column_stack([np.ones(n), X, Y])
                T = _impute_logit(Td, T, np.isnan(T0), rng) if ttype == "bin" else _impute_linear(Td, T, np.isnan(T0), rng)
            if np.isnan(Y0).any():
                Yd = design_Y(T, X)
                Y = _impute_logit(Yd, Y, np.isnan(Y0), rng) if ytype == "bin" else _impute_linear(Yd, Y, np.isnan(Y0), rng)
        Xmat = design_Y(T, X)
        betas.append(wlogit_fit(Xmat, Y) if ytype == "bin" else wols_fit(Xmat, Y))
    return np.mean(np.stack(betas, axis=0), axis=0)


def em_subset_beta(
    xtype: str,
    ttype: str,
    ytype: str,
    dag: str,
    T_obs: np.ndarray,
    X_obs: np.ndarray,
    Y_obs: np.ndarray,
    RY: np.ndarray,
    *,
    K: int,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    T_obs = np.asarray(T_obs, float)
    X_obs = np.asarray(X_obs, float)
    Y_obs = np.asarray(Y_obs, float)
    RY = np.asarray(RY, int)

    m_tx = np.isfinite(T_obs) & np.isfinite(X_obs)
    T1, X1, Y1, R1 = T_obs[m_tx], X_obs[m_tx], Y_obs[m_tx], RY[m_tx]
    obs = np.isfinite(Y1)

    if ytype == "bin":
        beta = wlogit_fit(design_Y(T1[obs], X1[obs]), Y1[obs])
        phi = wlogit_fit(design_Ry(dag, T1[obs], X1[obs], Y1[obs]), R1[obs])
        for _ in range(int(max_iter)):
            prev = np.concatenate([beta, phi])
            mis = ~obs
            if mis.any():
                Xmis = design_Y(T1[mis], X1[mis])
                p1 = sigmoid(Xmis @ beta)
                p0 = 1.0 - p1
                n_mis = int(mis.sum())
                if dag == "A1":
                    Z1 = Z0 = np.column_stack([np.ones(n_mis), X1[mis], T1[mis]])
                elif dag == "A2":
                    Z1 = np.column_stack([np.ones(n_mis), X1[mis], np.ones(n_mis)])
                    Z0 = np.column_stack([np.ones(n_mis), X1[mis], np.zeros(n_mis)])
                else:
                    Z1 = np.column_stack([np.ones(n_mis), T1[mis], np.ones(n_mis)])
                    Z0 = np.column_stack([np.ones(n_mis), T1[mis], np.zeros(n_mis)])
                pr0_y1 = 1.0 - sigmoid(Z1 @ phi)
                pr0_y0 = 1.0 - sigmoid(Z0 @ phi)
                w1 = p1 * pr0_y1
                w0 = p0 * pr0_y0
                denom = np.maximum(w1 + w0, 1e-12)
                w1, w0 = w1 / denom, w0 / denom

                Xb = np.vstack([
                    design_Y(T1[obs], X1[obs]),
                    Xmis,
                    Xmis,
                ])
                yb = np.concatenate([
                    Y1[obs].astype(float),
                    np.ones(n_mis),
                    np.zeros(n_mis),
                ])
                wb = np.concatenate([
                    np.ones(int(obs.sum())),
                    w1,
                    w0,
                ])
                beta = wlogit_fit(Xb, yb, wb)

                Zp = np.vstack([
                    design_Ry(dag, T1[obs], X1[obs], Y1[obs]),
                    Z1,
                    Z0,
                ])
                rp = np.concatenate([
                    np.ones(int(obs.sum())),
                    np.zeros(n_mis),
                    np.zeros(n_mis),
                ])
                wp = np.concatenate([
                    np.ones(int(obs.sum())),
                    w1,
                    w0,
                ])
                phi = wlogit_fit(Zp, rp, wp)
            curr = np.concatenate([beta, phi])
            if np.linalg.norm(curr - prev) <= tol * (1.0 + np.linalg.norm(prev)):
                break
        return beta

    beta = wols_fit(design_Y(T1[obs], X1[obs]), Y1[obs])
    sigma2 = w_resid_var(design_Y(T1[obs], X1[obs]), Y1[obs], beta, ddof=4)
    phi = wlogit_fit(design_Ry(dag, T1[obs], X1[obs], Y1[obs]), R1[obs])

    for _ in range(int(max_iter)):
        prev = np.concatenate([beta, [sigma2], phi])
        miss = ~obs
        XtWX = np.zeros((4, 4))
        XtWy = np.zeros(4)
        s_y2_total = 0.0

        Xobs = design_Y(T1[obs], X1[obs])
        yobs = Y1[obs]
        XtWX += Xobs.T @ Xobs
        XtWy += Xobs.T @ yobs
        s_y2_total += float(yobs @ yobs)

        Z_rows = [design_Ry(dag, T1[obs], X1[obs], Y1[obs])]
        r_rows = [R1[obs]]
        w_rows = [np.ones(int(obs.sum()))]

        if miss.any():
            Tm, Xm, Rm = T1[miss], X1[miss], R1[miss]
            mu = design_Y(Tm, Xm) @ beta
            sd = math.sqrt(max(sigma2, 1e-10))
            for i in range(len(Tm)):
                y_draw, base_w = normal_quadrature(float(mu[i]), sd, int(K))
                Z = design_Ry(dag, np.full(int(K), Tm[i]), np.full(int(K), Xm[i]), y_draw)
                p_r1 = sigmoid(Z @ phi)
                p_r = p_r1 if Rm[i] == 1 else 1.0 - p_r1
                w = base_w * p_r
                w = w / max(float(w.sum()), 1e-12)

                Xi = np.array([1.0, Tm[i], Xm[i], Tm[i] * Xm[i]])
                XtWX += np.outer(Xi, Xi)
                ybar = float(w @ y_draw)
                y2bar = float(w @ (y_draw * y_draw))
                XtWy += Xi * ybar
                s_y2_total += y2bar

                Z_rows.append(Z)
                r_rows.append(np.full(int(K), Rm[i]))
                w_rows.append(w)

        beta = np.linalg.solve(XtWX + 1e-10 * np.eye(4), XtWy)
        SSE = max(s_y2_total - 2.0 * float(beta @ XtWy) + float(beta @ (XtWX @ beta)), 1e-12)
        sigma2 = SSE / max(len(T1) - 4, 1)
        phi = wlogit_fit(np.vstack(Z_rows), np.concatenate(r_rows), np.concatenate(w_rows))

        curr = np.concatenate([beta, [sigma2], phi])
        if np.linalg.norm(curr - prev) <= tol * (1.0 + np.linalg.norm(prev)):
            break

    return beta


def _init_params(
    xtype: str,
    ttype: str,
    ytype: str,
    dag: str,
    X_obs: np.ndarray,
    T_obs: np.ndarray,
    Y_obs: np.ndarray,
    RX: np.ndarray,
    RT: np.ndarray,
    RY: np.ndarray,
) -> Dict[str, object]:
    X_obs = np.asarray(X_obs, float)
    T_obs = np.asarray(T_obs, float)
    Y_obs = np.asarray(Y_obs, float)

    params: Dict[str, object] = {}
    if xtype == "bin":
        px = float(np.clip(np.nanmean(X_obs), 0.001, 1 - 0.001))
        params["theta_x"] = np.array([math.log(px / (1 - px))])
        params["mu_x"], params["sigma_x"] = None, None
    else:
        mu_x = float(np.nanmean(X_obs))
        sigma_x = float(np.nanstd(X_obs))
        params["mu_x"], params["sigma_x"] = mu_x, max(sigma_x, 1e-4)
        params["theta_x"] = None

    m_tx = np.isfinite(T_obs) & np.isfinite(X_obs)
    if ttype == "bin":
        params["alpha"] = wlogit_fit(np.column_stack([np.ones(m_tx.sum()), X_obs[m_tx]]), T_obs[m_tx])
        params["sigma_t"] = None
    else:
        Xtx = np.column_stack([np.ones(m_tx.sum()), X_obs[m_tx]])
        params["alpha"] = wols_fit(Xtx, T_obs[m_tx])
        params["sigma_t"] = math.sqrt(max(w_resid_var(Xtx, T_obs[m_tx], params["alpha"], ddof=2), 1e-10))

    m_ytx = np.isfinite(Y_obs) & np.isfinite(T_obs) & np.isfinite(X_obs)
    Xy = design_Y(T_obs[m_ytx], X_obs[m_ytx])
    if ytype == "bin":
        params["beta"] = wlogit_fit(Xy, Y_obs[m_ytx])
        params["sigma_y"] = None
    else:
        params["beta"] = wols_fit(Xy, Y_obs[m_ytx])
        params["sigma_y"] = math.sqrt(max(w_resid_var(Xy, Y_obs[m_ytx], params["beta"], ddof=4), 1e-10))

    m_x = np.isfinite(X_obs)
    params["gamma"] = wlogit_fit(np.column_stack([np.ones(m_x.sum()), X_obs[m_x]]), RX[m_x])
    params["eta"] = wlogit_fit(np.column_stack([np.ones(m_tx.sum()), X_obs[m_tx], T_obs[m_tx]]), RT[m_tx])
    params["phi"] = wlogit_fit(design_Ry(dag, T_obs[m_ytx], X_obs[m_ytx], Y_obs[m_ytx]), RY[m_ytx])
    return params


def em_joint_beta(
    xtype: str,
    ttype: str,
    ytype: str,
    dag: str,
    T_obs: np.ndarray,
    X_obs: np.ndarray,
    Y_obs: np.ndarray,
    RX: np.ndarray,
    RT: np.ndarray,
    RY: np.ndarray,
    *,
    K: int,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    X_obs = np.asarray(X_obs, float)
    T_obs = np.asarray(T_obs, float)
    Y_obs = np.asarray(Y_obs, float)
    RX = np.asarray(RX, int)
    RT = np.asarray(RT, int)
    RY = np.asarray(RY, int)

    params = _init_params(xtype, ttype, ytype, dag, X_obs, T_obs, Y_obs, RX, RT, RY)
    gh_xi, gh_w = hermgauss(int(K))
    gh_w = gh_w / math.sqrt(math.pi)
    s2 = math.sqrt(2.0)

    for _ in range(int(max_iter)):
        prev_beta = np.asarray(params["beta"], float).copy()
        prev_sigma_y = None if params["sigma_y"] is None else float(params["sigma_y"])

        X_theta: List[List[float]] = []
        y_theta: List[float] = []
        w_theta: List[float] = []

        x_mu: List[float] = []
        w_mu: List[float] = []

        X_alpha: List[List[float]] = []
        y_alpha: List[float] = []
        w_alpha: List[float] = []

        X_beta: List[List[float]] = []
        y_beta: List[float] = []
        w_beta: List[float] = []

        XR: List[List[float]] = []
        y_rx: List[float] = []
        w_rx: List[float] = []

        TR: List[List[float]] = []
        y_rt: List[float] = []
        w_rt: List[float] = []

        YR: List[List[float]] = []
        y_ry: List[float] = []
        w_ry: List[float] = []

        for i in range(len(X_obs)):
            rx_i, rt_i, ry_i = int(RX[i]), int(RT[i]), int(RY[i])
            x_obs = float(X_obs[i]) if np.isfinite(X_obs[i]) else None
            t_obs = float(T_obs[i]) if np.isfinite(T_obs[i]) else None
            y_obs = float(Y_obs[i]) if np.isfinite(Y_obs[i]) else None

            x_vals = [int(x_obs)] if xtype == "bin" and x_obs is not None else ([0, 1] if xtype == "bin" else [None])
            t_vals = [int(t_obs)] if ttype == "bin" and t_obs is not None else ([0, 1] if ttype == "bin" else [None])
            y_vals = [int(y_obs)] if ytype == "bin" and y_obs is not None else ([0, 1] if ytype == "bin" else [None])

            L = 1
            if (xtype == "cont" and x_obs is None) or (ttype == "cont" and t_obs is None) or (ytype == "cont" and y_obs is None):
                L = int(K)

            states: List[Tuple[float, float, float]] = []
            logw: List[float] = []

            for xb in x_vals:
                for tb in t_vals:
                    for yb in y_vals:
                        for j in range(L):
                            base_w = 1.0
                            if xtype == "bin":
                                xv = float(xb)
                                if x_obs is None:
                                    px = sigmoid(np.array([params["theta_x"][0]]))[0]
                                    log_fx = math.log(px if xb == 1 else 1.0 - px)
                                else:
                                    log_fx = 0.0
                            else:
                                if x_obs is not None:
                                    xv = x_obs
                                else:
                                    xv = float(params["mu_x"] + params["sigma_x"] * s2 * gh_xi[j])
                                    base_w *= float(gh_w[j])
                                log_fx = 0.0

                            if ttype == "bin":
                                tv = float(tb)
                                if t_obs is None:
                                    pt = sigmoid(np.array([params["alpha"][0] + params["alpha"][1] * xv]))[0]
                                    log_ft = math.log(pt if tb == 1 else 1.0 - pt)
                                else:
                                    log_ft = 0.0
                            else:
                                if t_obs is not None:
                                    tv = t_obs
                                else:
                                    mu_t = float(params["alpha"][0] + params["alpha"][1] * xv)
                                    tv = mu_t + float(params["sigma_t"]) * s2 * gh_xi[j]
                                    base_w *= float(gh_w[j])
                                log_ft = 0.0

                            if ytype == "bin":
                                yv = float(yb)
                                if y_obs is None:
                                    py = sigmoid(np.array([
                                        params["beta"][0]
                                        + params["beta"][1] * tv
                                        + params["beta"][2] * xv
                                        + params["beta"][3] * tv * xv
                                    ]))[0]
                                    log_fy = math.log(py if yb == 1 else 1.0 - py)
                                else:
                                    log_fy = 0.0
                            else:
                                if y_obs is not None:
                                    yv = y_obs
                                else:
                                    mu_y = float(
                                        params["beta"][0]
                                        + params["beta"][1] * tv
                                        + params["beta"][2] * xv
                                        + params["beta"][3] * tv * xv
                                    )
                                    yv = mu_y + float(params["sigma_y"]) * s2 * gh_xi[j]
                                    base_w *= float(gh_w[j])
                                log_fy = 0.0

                            prx1 = sigmoid(np.array([params["gamma"][0] + params["gamma"][1] * xv]))[0]
                            prt1 = sigmoid(np.array([params["eta"][0] + params["eta"][1] * xv + params["eta"][2] * tv]))[0]
                            if dag == "A1":
                                pry1 = sigmoid(np.array([params["phi"][0] + params["phi"][1] * xv + params["phi"][2] * tv]))[0]
                            elif dag == "A2":
                                pry1 = sigmoid(np.array([params["phi"][0] + params["phi"][1] * xv + params["phi"][2] * yv]))[0]
                            else:
                                pry1 = sigmoid(np.array([params["phi"][0] + params["phi"][1] * tv + params["phi"][2] * yv]))[0]

                            log_m = (
                                math.log(prx1 if rx_i == 1 else 1.0 - prx1)
                                + math.log(prt1 if rt_i == 1 else 1.0 - prt1)
                                + math.log(pry1 if ry_i == 1 else 1.0 - pry1)
                            )
                            lw = (math.log(base_w) if base_w > 0 else -1e30) + log_fx + log_ft + log_fy + log_m
                            states.append((xv, tv, yv))
                            logw.append(lw)

            a = np.asarray(logw, float)
            w_state = np.exp(a - a.max())
            w_state = w_state / float(w_state.sum())

            for (xv, tv, yv), wi in zip(states, w_state):
                wi = float(wi)
                if xtype == "bin":
                    X_theta.append([1.0]); y_theta.append(float(int(round(xv)))); w_theta.append(wi)
                else:
                    x_mu.append(float(xv)); w_mu.append(wi)

                X_alpha.append([1.0, float(xv)])
                y_alpha.append(float(int(round(tv))) if ttype == "bin" else float(tv))
                w_alpha.append(wi)

                X_beta.append([1.0, float(tv), float(xv), float(tv) * float(xv)])
                y_beta.append(float(int(round(yv))) if ytype == "bin" else float(yv))
                w_beta.append(wi)

                XR.append([1.0, float(xv)])
                y_rx.append(float(rx_i))
                w_rx.append(wi)

                TR.append([1.0, float(xv), float(tv)])
                y_rt.append(float(rt_i))
                w_rt.append(wi)

                if dag == "A1":
                    YR.append([1.0, float(xv), float(tv)])
                elif dag == "A2":
                    YR.append([1.0, float(xv), float(yv)])
                else:
                    YR.append([1.0, float(tv), float(yv)])
                y_ry.append(float(ry_i))
                w_ry.append(wi)

        if xtype == "bin":
            params["theta_x"] = wlogit_fit(np.asarray(X_theta), np.asarray(y_theta), np.asarray(w_theta))
        else:
            w_mu_arr = np.asarray(w_mu)
            x_mu_arr = np.asarray(x_mu)
            sw = float(w_mu_arr.sum())
            mu_x = float((w_mu_arr * x_mu_arr).sum() / sw)
            ss = float((w_mu_arr * (x_mu_arr - mu_x) ** 2).sum())
            var_x = ss / max(sw - 1.0, 1.0)
            params["mu_x"], params["sigma_x"] = mu_x, math.sqrt(max(var_x, 1e-10))

        if ttype == "bin":
            params["alpha"] = wlogit_fit(np.asarray(X_alpha), np.asarray(y_alpha), np.asarray(w_alpha))
            params["sigma_t"] = None
        else:
            Xa = np.asarray(X_alpha)
            ya = np.asarray(y_alpha)
            wa = np.asarray(w_alpha)
            params["alpha"] = wols_fit(Xa, ya, wa)
            params["sigma_t"] = math.sqrt(max(w_resid_var(Xa, ya, params["alpha"], wa, ddof=2), 1e-10))

        Xb = np.asarray(X_beta)
        yb = np.asarray(y_beta)
        wb = np.asarray(w_beta)
        if ytype == "bin":
            params["beta"] = wlogit_fit(Xb, yb, wb)
            params["sigma_y"] = None
        else:
            params["beta"] = wols_fit(Xb, yb, wb)
            params["sigma_y"] = math.sqrt(max(w_resid_var(Xb, yb, params["beta"], wb, ddof=4), 1e-10))

        params["gamma"] = wlogit_fit(np.asarray(XR), np.asarray(y_rx), np.asarray(w_rx))
        params["eta"] = wlogit_fit(np.asarray(TR), np.asarray(y_rt), np.asarray(w_rt))
        params["phi"] = wlogit_fit(np.asarray(YR), np.asarray(y_ry), np.asarray(w_ry))

        cur_beta = np.asarray(params["beta"], float)
        if ytype == "bin":
            curr_vec = cur_beta
            prev_vec = prev_beta
        else:
            curr_vec = np.concatenate([cur_beta, [float(params["sigma_y"])]] )
            prev_vec = np.concatenate([prev_beta, [prev_sigma_y]])
        if np.linalg.norm(curr_vec - prev_vec) <= tol * (1.0 + np.linalg.norm(prev_vec)):
            break

    return np.asarray(params["beta"], float)


TYPE_COMBOS: List[Tuple[str, str, str]] = [
    ("bin", "bin", "bin"),
    ("bin", "bin", "cont"),
    ("bin", "cont", "bin"),
    ("bin", "cont", "cont"),
    ("cont", "bin", "bin"),
    ("cont", "bin", "cont"),
    ("cont", "cont", "bin"),
    ("cont", "cont", "cont"),
]


def scenario_label(xtype: str, ttype: str, ytype: str) -> str:
    return f"X:{'BIN' if xtype=='bin' else 'CONT'} T:{'BIN' if ttype=='bin' else 'CONT'} Y:{'BIN' if ytype=='bin' else 'CONT'}"


METHODS: Tuple[str, ...] = (
    "Oracle",
    "CCA",
    "X-miss-ind + CCA",
    "MI (restricted)",
    "MI (all)",
    "Para",
    "Para (full)",
)


def one_rep(
    *,
    xtype: str,
    ttype: str,
    ytype: str,
    dag: str,
    seedseq: np.random.SeedSequence,
    N: int,
    m_imp: int,
    cycles: int,
    mi_variants: str,
    subset_kwargs: Dict[str, float],
    joint_kwargs: Dict[str, float],
    mnar_scale: float,
    x_ref_bin: float,
    x_ref_cont: float,
    t0: float,
    t1: float,
    dgp: str,
    metric: str,
) -> List[Dict[str, float]]:
    rng = np.random.default_rng(seedseq)
    bp, cp = make_params(dgp)
    dat = simulate_once(N, dag, xtype, ttype, ytype, rng, bp, cp, mnar_scale=mnar_scale)

    Xobs, Tobs, Yobs = dat["X_obs"], dat["T_obs"], dat["Y_obs"]
    Xtrue, Ttrue, Ytrue = dat["X"], dat["T"], dat["Y"]
    RX, RT, RY = dat["RX"], dat["RT"], dat["RY"]

    x_ref = x_ref_bin if xtype == "bin" else x_ref_cont
    if metric == "diff":
        cate_true = 0.0
        out_key = "cate_diff"
    elif metric == "pct":
        beta_true = np.array([bp.beta0, bp.beta_t, bp.beta_x, bp.beta_tx]) if ytype == "bin" else np.array([cp.beta0, cp.beta_t, cp.beta_x, cp.beta_tx])
        cate_true = cate_from_beta(ytype, beta_true, x_ref, t0, t1)
        out_key = "pct_bias_cate"
    else:
        raise ValueError("metric must be 'diff' or 'pct'")

    methods = ["Oracle", "CCA", "X-miss-ind + CCA"]
    if mi_variants in ("both", "restricted"):
        methods.append("MI (restricted)")
    if mi_variants in ("both", "all"):
        methods.append("MI (all)")
    methods += ["Para", "Para (full)"]

    rows: List[Dict[str, float]] = []
    scen = scenario_label(xtype, ttype, ytype)

    for mname in methods:
        rng_m = np.random.default_rng(rng.integers(0, 2**32 - 1))

        if mname == "Oracle":
            b = oracle_beta(ytype, Ttrue, Xtrue, Ytrue)
            cate_hat = cate_from_beta(ytype, b, x_ref, t0, t1)
        elif mname == "CCA":
            b = cca_beta(ytype, Tobs, Xobs, Yobs)
            cate_hat = cate_from_beta(ytype, b, x_ref, t0, t1)
        elif mname == "X-miss-ind + CCA":
            b = xmi_beta(xtype, ytype, Tobs, Xobs, Yobs, RT, RY)
            cate_hat = cate_from_xmi(ytype, xtype, b, x_ref, t0, t1)
        elif mname == "MI (restricted)":
            b = mi_beta(xtype, ttype, ytype, Tobs, Xobs, Yobs, m=m_imp, cycles=cycles, rng=rng_m, predictors="restricted")
            cate_hat = cate_from_beta(ytype, b, x_ref, t0, t1)
        elif mname == "MI (all)":
            b = mi_beta(xtype, ttype, ytype, Tobs, Xobs, Yobs, m=m_imp, cycles=cycles, rng=rng_m, predictors="all")
            cate_hat = cate_from_beta(ytype, b, x_ref, t0, t1)
        elif mname == "Para":
            b = em_subset_beta(xtype, ttype, ytype, dag, Tobs, Xobs, Yobs, RY, **subset_kwargs)
            cate_hat = cate_from_beta(ytype, b, x_ref, t0, t1)
        else:
            b = em_joint_beta(xtype, ttype, ytype, dag, Tobs, Xobs, Yobs, RX, RT, RY, **joint_kwargs)
            cate_hat = cate_from_beta(ytype, b, x_ref, t0, t1)

        if metric == "diff":
            out = float(cate_hat - cate_true)
        else:
            denom = abs(cate_true) if abs(cate_true) > 1e-12 else np.nan
            out = float(100.0 * (cate_hat - cate_true) / denom) if np.isfinite(denom) else float("nan")

        rows.append({"scenario": scen, "dag": dag, "method": mname, out_key: out})

    return rows


def _task_one_rep(task: Dict[str, object]) -> List[Dict[str, float]]:
    return one_rep(**task)


def run_grid(
    *,
    N: int,
    n_sims: int,
    seed: int,
    dags_all: Sequence[str],
    dags_run: Sequence[str],
    metric: str,
    dgp: str,
    m_imp: int,
    cycles: int,
    mi_variants: str,
    subset_kwargs: Dict[str, float],
    joint_kwargs: Dict[str, float],
    mnar_scale: float,
    x_ref_bin: float,
    x_ref_cont: float,
    t0: float,
    t1: float,
    n_jobs: int = 1,
) -> List[Dict[str, float]]:
    ss = np.random.SeedSequence(int(seed))
    total = len(TYPE_COMBOS) * len(dags_all) * int(n_sims)
    seeds = ss.spawn(total)

    tasks: List[Dict[str, object]] = []
    idx = 0
    for xtype, ttype, ytype in TYPE_COMBOS:
        for dag in dags_all:
            for _ in range(int(n_sims)):
                if dag in dags_run:
                    tasks.append(
                        dict(
                            xtype=xtype,
                            ttype=ttype,
                            ytype=ytype,
                            dag=dag,
                            seedseq=seeds[idx],
                            N=int(N),
                            m_imp=int(m_imp),
                            cycles=int(cycles),
                            mi_variants=str(mi_variants),
                            subset_kwargs=subset_kwargs,
                            joint_kwargs=joint_kwargs,
                            mnar_scale=float(mnar_scale),
                            x_ref_bin=float(x_ref_bin),
                            x_ref_cont=float(x_ref_cont),
                            t0=float(t0),
                            t1=float(t1),
                            dgp=str(dgp),
                            metric=str(metric),
                        )
                    )
                idx += 1

    rows: List[Dict[str, float]] = []
    if int(n_jobs) <= 1:
        for task in tasks:
            rows.extend(one_rep(**task))
        return rows

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=int(n_jobs)) as ex:
        for chunk in ex.map(_task_one_rep, tasks):
            rows.extend(chunk)
    return rows


def save_pkl(rows: List[dict], path: str, meta: dict) -> None:
    with open(path, "wb") as f:
        pickle.dump({"rows": rows, "meta": meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
