"""Data-generating process of the simulation study (Section 5.1, Table S2)."""

from dataclasses import dataclass

import numpy as np

T0 = 0.0
T1 = 1.0

# The eight combinations of binary and continuous X / T / Y.
TYPE_COMBOS = (
    ("bin", "bin", "bin"),
    ("bin", "bin", "cont"),
    ("bin", "cont", "bin"),
    ("bin", "cont", "cont"),
    ("cont", "bin", "bin"),
    ("cont", "bin", "cont"),
    ("cont", "cont", "bin"),
    ("cont", "cont", "cont"),
)

TARGET_RESPONSE_RATE = 0.8


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, float), -35.0, 35.0)))


@dataclass(frozen=True)
class Design:
    """The assumption, the data types of X, T and Y, and the covariate value of the CATE."""

    dag: str
    xtype: str
    ttype: str
    ytype: str
    x_ref: float = 0.0


def x_values(xtype):
    """Covariate values at which the CATE is reported."""
    return [0.0, 1.0] if xtype == "bin" else [-1.0, 0.0, 1.0]


@dataclass(frozen=True)
class DGP:
    """Parameter values of Table S2."""

    # Covariate X
    p_x: float = 0.5
    mu_x: float = 0.2
    sigma_x: float = 1.0
    # Treatment T given X
    alpha0_bin: float = -0.3
    alpha0_cont: float = 0.5
    alpha_x: float = 0.9
    sigma_t: float = 1.0
    # Outcome Y given (T, X)
    beta0_bin: float = -0.4
    beta0_cont: float = -0.3
    beta_t_bin: float = 1.1
    beta_t_cont: float = 1.0
    beta_x_bin: float = 0.9
    beta_x_cont: float = 0.8
    beta_tx_bin: float = 0.5
    beta_tx_cont: float = 0.5
    sigma_y: float = 1.0
    # Covariate response R^X given (X, T)
    gamma0_bin: float = 1.0
    gamma0_cont: float = 0.6
    gamma_x_bin: float = 0.6
    gamma_x_cont: float = -1.0
    gamma_t_bin: float = -0.4
    gamma_t_cont: float = 0.6
    # Treatment response R^T given (R^X, X, T)
    eta0_bin: float = 0.9
    eta0_cont: float = 0.2
    eta_x_bin: float = 0.4
    eta_x_cont: float = -0.6
    eta_t_bin: float = 0.4
    eta_t_cont: float = -0.4
    eta_r: float = 0.5
    # Outcome response R^Y
    phi0_bin: float = 0.3
    phi0_cont: float = 0.3
    phi_x_bin: float = -0.8
    phi_x_cont: float = -0.4
    phi_t_bin: float = 0.9
    phi_t_cont: float = -0.4
    phi_y_bin: float = 2.2
    phi_y_cont: float = -1.8
    phi_rx: float = 0.4
    phi_rt: float = 0.4


# Null-effect design (Section S5.2)
NULL_DGP = DGP(beta_t_bin=0.0, beta_t_cont=0.0, beta_tx_bin=0.0, beta_tx_cont=0.0)


def true_cate(design, dgp):
    """True CATE at design.x_ref."""
    x = design.x_ref
    if design.ytype == "cont":
        return (dgp.beta_t_cont + dgp.beta_tx_cont * x) * (T1 - T0)

    def p(t):
        eta = dgp.beta0_bin + dgp.beta_t_bin * t + dgp.beta_x_bin * x + dgp.beta_tx_bin * t * x
        return float(expit(np.array([eta]))[0])

    return p(T1) - p(T0)


def _calibrate_intercept(eta, target):
    """Intercept shift that sets the response rate to TARGET_RESPONSE_RATE."""
    lo, hi = -30.0, 30.0
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        if float(np.mean(expit(eta + mid))) > target:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-7:
            break
    return 0.5 * (lo + hi)


def _draw_response(eta, rng):
    eta = eta + _calibrate_intercept(eta, TARGET_RESPONSE_RATE)
    return rng.binomial(1, expit(eta)).astype(int)


def simulate_dataset(design, N, seed, dgp):
    """Full data, observed data (NaN where missing) and response indicators of one dataset."""
    rng = np.random.default_rng(int(seed))
    xtype, ttype, ytype = design.xtype, design.ttype, design.ytype

    # Full data
    if xtype == "bin":
        X = rng.binomial(1, dgp.p_x, size=int(N)).astype(float)
    else:
        X = rng.normal(dgp.mu_x, dgp.sigma_x, size=int(N)).astype(float)

    if ttype == "bin":
        T = rng.binomial(1, expit(dgp.alpha0_bin + dgp.alpha_x * X)).astype(float)
    else:
        T = rng.normal(dgp.alpha0_cont + dgp.alpha_x * X, dgp.sigma_t, size=int(N)).astype(float)

    if ytype == "bin":
        eta_y = dgp.beta0_bin + dgp.beta_t_bin * T + dgp.beta_x_bin * X + dgp.beta_tx_bin * T * X
        Y = rng.binomial(1, expit(eta_y)).astype(float)
    else:
        mu_y = (dgp.beta0_cont + dgp.beta_t_cont * T + dgp.beta_x_cont * X
                + dgp.beta_tx_cont * T * X)
        Y = rng.normal(mu_y, dgp.sigma_y, size=int(N)).astype(float)

    # Response indicators
    if xtype == "bin":
        eta_rx = dgp.gamma0_bin + dgp.gamma_x_bin * X + dgp.gamma_t_bin * T
    else:
        eta_rx = dgp.gamma0_cont + dgp.gamma_x_cont * X + dgp.gamma_t_cont * T
    RX = _draw_response(eta_rx, rng)

    if ttype == "bin":
        eta_rt = dgp.eta0_bin + dgp.eta_x_bin * X + dgp.eta_t_bin * T + dgp.eta_r * RX
    else:
        eta_rt = dgp.eta0_cont + dgp.eta_x_cont * X + dgp.eta_t_cont * T + dgp.eta_r * RX
    RT = _draw_response(eta_rt, rng)

    if ytype == "bin":
        phi0, phi_x, phi_t, phi_y = dgp.phi0_bin, dgp.phi_x_bin, dgp.phi_t_bin, dgp.phi_y_bin
    else:
        phi0, phi_x, phi_t, phi_y = dgp.phi0_cont, dgp.phi_x_cont, dgp.phi_t_cont, dgp.phi_y_cont

    eta_ry = phi0 + dgp.phi_rx * RX + dgp.phi_rt * RT
    if design.dag == "A1":
        eta_ry = eta_ry + phi_x * X + phi_t * T
    elif design.dag == "A2":
        eta_ry = eta_ry + phi_x * X + phi_y * Y
    else:
        eta_ry = eta_ry + phi_t * T + phi_y * Y
    RY = _draw_response(eta_ry, rng)

    X_obs, T_obs, Y_obs = X.copy(), T.copy(), Y.copy()
    X_obs[RX == 0] = np.nan
    T_obs[RT == 0] = np.nan
    Y_obs[RY == 0] = np.nan

    return {
        "X": X, "T": T, "Y": Y,
        "X_obs": X_obs, "T_obs": T_obs, "Y_obs": Y_obs,
        "RX": RX, "RT": RT, "RY": RY,
    }
