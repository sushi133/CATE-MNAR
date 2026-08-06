"""The estimators compared in the simulation, other than NP/2SLS (Section 5.1):
Oracle, CCA, MI, Para (the subset EM of Section 4.2), and Para (full).

Each estimator returns the outcome coefficients beta of P_beta(y | x, t); the CATE at a
covariate value follows from cate_from_beta.
"""

import math

import numpy as np
from numpy.polynomial.hermite import hermgauss

from dgp import T0, T1, expit

# Imputations and chained-equation cycles for MI; quadrature points, iteration cap and
# convergence tolerance for the EM estimators.
MI_IMPUTATIONS = 5
MI_CYCLES = 4
EM_QUAD_POINTS = 12
EM_MAX_ITER = 30
EM_TOL = 1e-4


# Weighted least squares and logistic regression

def wlogit_fit(X, y, w=None, reg=1e-6, max_iter=60, tol=1e-6):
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
    """Weighted least squares, with a small ridge for numerical stability."""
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


def _gauss_hermite(mu, sd, K):
    """Gauss-Hermite nodes and weights for integrating out a normal latent outcome in the
    E-step."""
    xi, wi = hermgauss(K)
    return mu + sd * math.sqrt(2.0) * xi, wi / math.sqrt(math.pi)


def cate_from_beta(ytype, beta, x):
    """The CATE at covariate value x implied by outcome coefficients beta."""
    b0, bt, bx, btx = map(float, np.asarray(beta, float)[:4])
    if ytype == "bin":
        def p(t):
            return float(expit(b0 + bt * t + bx * x + btx * t * x))
        return p(T1) - p(T0)
    return (T1 - T0) * (bt + btx * x)


# Oracle and complete-case

def oracle_beta(ytype, T, X, Y):
    """Oracle: the outcome model fitted to the complete data."""
    Xmat = design_Y(T, X)
    return wlogit_fit(Xmat, Y) if ytype == "bin" else wols_fit(Xmat, Y)


def cca_beta(ytype, T_obs, X_obs, Y_obs):
    """CCA: the outcome model fitted to the units with X, T and Y all observed."""
    m = np.isfinite(T_obs) & np.isfinite(X_obs) & np.isfinite(Y_obs)
    Xmat = design_Y(T_obs[m], X_obs[m])
    return wlogit_fit(Xmat, Y_obs[m]) if ytype == "bin" else wols_fit(Xmat, Y_obs[m])


# Multiple imputation

def _impute_linear(X, y, mis, rng):
    """Fill the missing entries of a continuous variable with one posterior draw."""
    obs = ~mis
    theta = wols_fit(X[obs], y[obs])
    s2 = w_resid_var(X[obs], y[obs], theta, ddof=X.shape[1])
    y[mis] = X[mis] @ theta + rng.normal(0.0, math.sqrt(max(s2, 1e-8)), size=int(mis.sum()))
    return y


def _impute_logit(X, y, mis, rng):
    """Fill the missing entries of a binary variable with one posterior draw."""
    obs = ~mis
    theta = wlogit_fit(X[obs], y[obs])
    y[mis] = rng.binomial(1, expit(X[mis] @ theta)).astype(float)
    return y


def mi_beta(xtype, ttype, ytype, T_obs, X_obs, Y_obs, rng):
    """MI: chained-equation imputation of X, T and Y, with the outcome coefficients
    averaged over the completed datasets."""
    n = len(X_obs)
    X0 = np.asarray(X_obs, float)
    T0_obs = np.asarray(T_obs, float)
    Y0 = np.asarray(Y_obs, float)

    def init_fill(v0, vtype):
        v = v0.copy()
        mis = np.isnan(v)
        if vtype == "bin":
            p = float(np.clip(np.nanmean(v), 0.001, 1 - 0.001))
            v[mis] = rng.binomial(1, p, size=int(mis.sum()))
        else:
            v[mis] = float(np.nanmean(v))
        return v

    betas = []
    for _ in range(MI_IMPUTATIONS):
        X = init_fill(X0, xtype)
        T = init_fill(T0_obs, ttype)
        Y = init_fill(Y0, ytype)
        for _ in range(MI_CYCLES):
            Xd = np.column_stack([np.ones(n), T, Y])
            X = (_impute_logit if xtype == "bin" else _impute_linear)(Xd, X, np.isnan(X0), rng)
            Td = np.column_stack([np.ones(n), X, Y])
            T = (_impute_logit if ttype == "bin" else _impute_linear)(Td, T, np.isnan(T0_obs), rng)
            Yd = design_Y(T, X)
            Y = (_impute_logit if ytype == "bin" else _impute_linear)(Yd, Y, np.isnan(Y0), rng)
        Xmat = design_Y(T, X)
        betas.append(wlogit_fit(Xmat, Y) if ytype == "bin" else wols_fit(Xmat, Y))
    return np.mean(np.stack(betas, axis=0), axis=0)


# Para: EM on the subset with (X, T) observed

def em_subset_beta(xtype, ttype, ytype, dag, T_obs, X_obs, Y_obs, RY):
    """Para, the parametric estimator of Section 4.2. Runs EM on the subset with (X, T)
    observed, specifying only the outcome and outcome-response models."""
    T_obs = np.asarray(T_obs, float)
    X_obs = np.asarray(X_obs, float)
    Y_obs = np.asarray(Y_obs, float)
    RY = np.asarray(RY, int)

    keep = np.isfinite(T_obs) & np.isfinite(X_obs)
    T, X, Y, R = T_obs[keep], X_obs[keep], Y_obs[keep], RY[keep]
    obs = np.isfinite(Y)
    mis = ~obs
    n_obs, n_mis = int(obs.sum()), int(mis.sum())

    if ytype == "bin":
        # The latent outcome is binary, so the E-step is an exact two-point mixture.
        beta = wlogit_fit(design_Y(T[obs], X[obs]), Y[obs])
        phi = wlogit_fit(design_RY(dag, T[obs], X[obs], Y[obs]), R[obs])
        Xmis = design_Y(T[mis], X[mis])
        Z1 = design_RY(dag, T[mis], X[mis], np.ones(n_mis))
        Z0 = design_RY(dag, T[mis], X[mis], np.zeros(n_mis))

        for _ in range(EM_MAX_ITER):
            prev = np.concatenate([beta, phi])

            p1 = expit(Xmis @ beta)
            w1 = p1 * (1.0 - expit(Z1 @ phi))
            w0 = (1.0 - p1) * (1.0 - expit(Z0 @ phi))
            denom = np.maximum(w1 + w0, 1e-12)
            w1, w0 = w1 / denom, w0 / denom
            weights = np.concatenate([np.ones(n_obs), w1, w0])

            beta = wlogit_fit(
                np.vstack([design_Y(T[obs], X[obs]), Xmis, Xmis]),
                np.concatenate([Y[obs], np.ones(n_mis), np.zeros(n_mis)]),
                weights,
            )
            phi = wlogit_fit(
                np.vstack([design_RY(dag, T[obs], X[obs], Y[obs]), Z1, Z0]),
                np.concatenate([np.ones(n_obs), np.zeros(n_mis), np.zeros(n_mis)]),
                weights,
            )
            if np.linalg.norm(np.concatenate([beta, phi]) - prev) <= EM_TOL * (1.0 + np.linalg.norm(prev)):
                break
        return beta

    # A continuous latent outcome is integrated out by quadrature, so a unit with Y missing
    # contributes a weighted set of candidate outcomes rather than a single value.
    Xobs = design_Y(T[obs], X[obs])
    beta = wols_fit(Xobs, Y[obs])
    sigma2 = w_resid_var(Xobs, Y[obs], beta, ddof=4)
    phi = wlogit_fit(design_RY(dag, T[obs], X[obs], Y[obs]), R[obs])

    for _ in range(EM_MAX_ITER):
        prev = np.concatenate([beta, [sigma2], phi])

        # M-step sufficient statistics: the units with Y observed, plus the quadrature
        # points contributed below by the units without.
        XtWX = Xobs.T @ Xobs
        XtWy = Xobs.T @ Y[obs]
        sum_y2 = float(Y[obs] @ Y[obs])
        Z_rows = [design_RY(dag, T[obs], X[obs], Y[obs])]
        r_rows = [R[obs]]
        w_rows = [np.ones(n_obs)]

        sd = math.sqrt(max(sigma2, 1e-10))
        mu = design_Y(T[mis], X[mis]) @ beta
        for i, (ti, xi, ri) in enumerate(zip(T[mis], X[mis], R[mis])):
            y_draw, base_w = _gauss_hermite(float(mu[i]), sd, EM_QUAD_POINTS)
            Z = design_RY(dag, np.full(EM_QUAD_POINTS, ti), np.full(EM_QUAD_POINTS, xi), y_draw)
            p_r1 = expit(Z @ phi)
            w = base_w * (p_r1 if ri == 1 else 1.0 - p_r1)
            w = w / max(float(w.sum()), 1e-12)

            row = np.array([1.0, ti, xi, ti * xi])
            XtWX += np.outer(row, row)
            XtWy += row * float(w @ y_draw)
            sum_y2 += float(w @ (y_draw * y_draw))

            Z_rows.append(Z)
            r_rows.append(np.full(EM_QUAD_POINTS, ri))
            w_rows.append(w)

        beta = np.linalg.solve(XtWX + 1e-10 * np.eye(4), XtWy)
        sse = max(sum_y2 - 2.0 * float(beta @ XtWy) + float(beta @ (XtWX @ beta)), 1e-12)
        sigma2 = sse / max(len(T) - 4, 1)
        phi = wlogit_fit(np.vstack(Z_rows), np.concatenate(r_rows), np.concatenate(w_rows))

        curr = np.concatenate([beta, [sigma2], phi])
        if np.linalg.norm(curr - prev) <= EM_TOL * (1.0 + np.linalg.norm(prev)):
            break

    return beta


# Para (full): EM on the full observed-data likelihood

def _init_joint_params(xtype, ttype, ytype, dag, X_obs, T_obs, Y_obs, RX, RT, RY):
    """Starting values for em_joint_beta. Each component is fitted on the units where the
    variables entering it are observed."""
    params = {"theta_x": None, "mu_x": None, "sigma_x": None, "sigma_t": None, "sigma_y": None}

    if xtype == "bin":
        px = float(np.clip(np.nanmean(X_obs), 0.001, 1 - 0.001))
        params["theta_x"] = np.array([math.log(px / (1 - px))])
    else:
        params["mu_x"] = float(np.nanmean(X_obs))
        params["sigma_x"] = max(float(np.nanstd(X_obs)), 1e-4)

    m_tx = np.isfinite(T_obs) & np.isfinite(X_obs)
    Xtx = np.column_stack([np.ones(m_tx.sum()), X_obs[m_tx]])
    if ttype == "bin":
        params["alpha"] = wlogit_fit(Xtx, T_obs[m_tx])
    else:
        params["alpha"] = wols_fit(Xtx, T_obs[m_tx])
        params["sigma_t"] = math.sqrt(max(w_resid_var(Xtx, T_obs[m_tx], params["alpha"], ddof=2), 1e-10))

    m_all = m_tx & np.isfinite(Y_obs)
    Xy = design_Y(T_obs[m_all], X_obs[m_all])
    if ytype == "bin":
        params["beta"] = wlogit_fit(Xy, Y_obs[m_all])
    else:
        params["beta"] = wols_fit(Xy, Y_obs[m_all])
        params["sigma_y"] = math.sqrt(max(w_resid_var(Xy, Y_obs[m_all], params["beta"], ddof=4), 1e-10))

    m_x = np.isfinite(X_obs)
    params["gamma"] = wlogit_fit(np.column_stack([np.ones(m_x.sum()), X_obs[m_x]]), RX[m_x])
    params["eta"] = wlogit_fit(np.column_stack([np.ones(m_tx.sum()), X_obs[m_tx], T_obs[m_tx]]), RT[m_tx])
    params["phi"] = wlogit_fit(design_RY(dag, T_obs[m_all], X_obs[m_all], Y_obs[m_all]), RY[m_all])
    return params


def em_joint_beta(xtype, ttype, ytype, dag, T_obs, X_obs, Y_obs, RX, RT, RY):
    """Para (full): EM over the full joint model, which also specifies the (X, T, R^X, R^T)
    components. It is the cautionary benchmark of Section 5.1, since the joint law is not
    identified under Assumptions 1-3."""
    X_obs = np.asarray(X_obs, float)
    T_obs = np.asarray(T_obs, float)
    Y_obs = np.asarray(Y_obs, float)
    RX, RT, RY = np.asarray(RX, int), np.asarray(RT, int), np.asarray(RY, int)

    params = _init_joint_params(xtype, ttype, ytype, dag, X_obs, T_obs, Y_obs, RX, RT, RY)
    gh_nodes, gh_w = hermgauss(EM_QUAD_POINTS)
    gh_w = gh_w / math.sqrt(math.pi)
    root2 = math.sqrt(2.0)

    for _ in range(EM_MAX_ITER):
        prev_beta = np.asarray(params["beta"], float).copy()
        prev_sigma_y = None if params["sigma_y"] is None else float(params["sigma_y"])

        X_theta, y_theta, x_mu = [], [], []
        X_alpha, y_alpha = [], []
        X_beta, y_beta = [], []
        X_gamma, X_eta, X_phi = [], [], []
        y_rx, y_rt, y_ry = [], [], []
        weights = []

        # E-step: enumerate the possible values of whichever of X, T and Y a unit is
        # missing, and weight each combination by the current model.
        for i in range(len(X_obs)):
            rx_i, rt_i, ry_i = int(RX[i]), int(RT[i]), int(RY[i])
            x_obs = float(X_obs[i]) if np.isfinite(X_obs[i]) else None
            t_obs = float(T_obs[i]) if np.isfinite(T_obs[i]) else None
            y_obs = float(Y_obs[i]) if np.isfinite(Y_obs[i]) else None

            x_vals = [int(x_obs)] if xtype == "bin" and x_obs is not None else ([0, 1] if xtype == "bin" else [None])
            t_vals = [int(t_obs)] if ttype == "bin" and t_obs is not None else ([0, 1] if ttype == "bin" else [None])
            y_vals = [int(y_obs)] if ytype == "bin" and y_obs is not None else ([0, 1] if ytype == "bin" else [None])

            n_quad = 1
            if ((xtype == "cont" and x_obs is None) or (ttype == "cont" and t_obs is None)
                    or (ytype == "cont" and y_obs is None)):
                n_quad = EM_QUAD_POINTS

            states = []
            logw = []

            for xb in x_vals:
                for tb in t_vals:
                    for yb in y_vals:
                        for j in range(n_quad):
                            base_w = 1.0
                            log_fx = log_ft = log_fy = 0.0

                            if xtype == "bin":
                                xv = float(xb)
                                if x_obs is None:
                                    px = float(expit(params["theta_x"][0]))
                                    log_fx = math.log(px if xb == 1 else 1.0 - px)
                            elif x_obs is not None:
                                xv = x_obs
                            else:
                                xv = float(params["mu_x"] + params["sigma_x"] * root2 * gh_nodes[j])
                                base_w *= float(gh_w[j])

                            if ttype == "bin":
                                tv = float(tb)
                                if t_obs is None:
                                    pt = float(expit(params["alpha"][0] + params["alpha"][1] * xv))
                                    log_ft = math.log(pt if tb == 1 else 1.0 - pt)
                            elif t_obs is not None:
                                tv = t_obs
                            else:
                                mu_t = float(params["alpha"][0] + params["alpha"][1] * xv)
                                tv = mu_t + float(params["sigma_t"]) * root2 * gh_nodes[j]
                                base_w *= float(gh_w[j])

                            eta_y = (params["beta"][0] + params["beta"][1] * tv
                                     + params["beta"][2] * xv + params["beta"][3] * tv * xv)
                            if ytype == "bin":
                                yv = float(yb)
                                if y_obs is None:
                                    py = float(expit(eta_y))
                                    log_fy = math.log(py if yb == 1 else 1.0 - py)
                            elif y_obs is not None:
                                yv = y_obs
                            else:
                                yv = float(eta_y) + float(params["sigma_y"]) * root2 * gh_nodes[j]
                                base_w *= float(gh_w[j])

                            prx1 = float(expit(params["gamma"][0] + params["gamma"][1] * xv))
                            prt1 = float(expit(params["eta"][0] + params["eta"][1] * xv
                                               + params["eta"][2] * tv))
                            if dag == "A1":
                                z_phi = [params["phi"][0], params["phi"][1] * xv, params["phi"][2] * tv]
                            elif dag == "A2":
                                z_phi = [params["phi"][0], params["phi"][1] * xv, params["phi"][2] * yv]
                            else:
                                z_phi = [params["phi"][0], params["phi"][1] * tv, params["phi"][2] * yv]
                            pry1 = float(expit(sum(z_phi)))

                            log_m = (math.log(prx1 if rx_i == 1 else 1.0 - prx1)
                                     + math.log(prt1 if rt_i == 1 else 1.0 - prt1)
                                     + math.log(pry1 if ry_i == 1 else 1.0 - pry1))
                            states.append((xv, tv, yv))
                            logw.append((math.log(base_w) if base_w > 0 else -1e30)
                                        + log_fx + log_ft + log_fy + log_m)

            a = np.asarray(logw, float)
            w_state = np.exp(a - a.max())
            w_state = w_state / float(w_state.sum())

            for (xv, tv, yv), wi in zip(states, w_state):
                wi = float(wi)
                if xtype == "bin":
                    X_theta.append([1.0])
                    y_theta.append(float(int(round(xv))))
                else:
                    x_mu.append(float(xv))
                X_alpha.append([1.0, xv])
                y_alpha.append(float(int(round(tv))) if ttype == "bin" else float(tv))
                X_beta.append([1.0, tv, xv, tv * xv])
                y_beta.append(float(int(round(yv))) if ytype == "bin" else float(yv))
                X_gamma.append([1.0, xv])
                y_rx.append(float(rx_i))
                X_eta.append([1.0, xv, tv])
                y_rt.append(float(rt_i))
                if dag == "A1":
                    X_phi.append([1.0, xv, tv])
                elif dag == "A2":
                    X_phi.append([1.0, xv, yv])
                else:
                    X_phi.append([1.0, tv, yv])
                y_ry.append(float(ry_i))
                weights.append(wi)

        # M-step: refit every component on the weighted latent states.
        w_arr = np.asarray(weights)

        if xtype == "bin":
            params["theta_x"] = wlogit_fit(np.asarray(X_theta), np.asarray(y_theta), w_arr)
        else:
            x_mu_arr = np.asarray(x_mu)
            sw = float(w_arr.sum())
            mu_x = float((w_arr * x_mu_arr).sum() / sw)
            var_x = float((w_arr * (x_mu_arr - mu_x) ** 2).sum()) / max(sw - 1.0, 1.0)
            params["mu_x"], params["sigma_x"] = mu_x, math.sqrt(max(var_x, 1e-10))

        Xa, ya = np.asarray(X_alpha), np.asarray(y_alpha)
        if ttype == "bin":
            params["alpha"] = wlogit_fit(Xa, ya, w_arr)
        else:
            params["alpha"] = wols_fit(Xa, ya, w_arr)
            params["sigma_t"] = math.sqrt(max(w_resid_var(Xa, ya, params["alpha"], w_arr, ddof=2), 1e-10))

        Xb, yb_arr = np.asarray(X_beta), np.asarray(y_beta)
        if ytype == "bin":
            params["beta"] = wlogit_fit(Xb, yb_arr, w_arr)
        else:
            params["beta"] = wols_fit(Xb, yb_arr, w_arr)
            params["sigma_y"] = math.sqrt(max(w_resid_var(Xb, yb_arr, params["beta"], w_arr, ddof=4), 1e-10))

        params["gamma"] = wlogit_fit(np.asarray(X_gamma), np.asarray(y_rx), w_arr)
        params["eta"] = wlogit_fit(np.asarray(X_eta), np.asarray(y_rt), w_arr)
        params["phi"] = wlogit_fit(np.asarray(X_phi), np.asarray(y_ry), w_arr)

        cur_beta = np.asarray(params["beta"], float)
        if ytype == "bin":
            curr_vec, prev_vec = cur_beta, prev_beta
        else:
            curr_vec = np.concatenate([cur_beta, [float(params["sigma_y"])]])
            prev_vec = np.concatenate([prev_beta, [prev_sigma_y]])
        if np.linalg.norm(curr_vec - prev_vec) <= EM_TOL * (1.0 + np.linalg.norm(prev_vec)):
            break

    return np.asarray(params["beta"], float)
