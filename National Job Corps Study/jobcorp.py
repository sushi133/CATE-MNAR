"""Job Corps analysis (baseline + sensitivity).
Run: python jobcorp.py
Outputs: jobcorp_results.csv, jobcorp_baseline.png, jobcorp_sens.png
"""


from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Config
CSV_PATH = "Jobcorpdata.csv"

OUT_CSV = "jobcorp_results.csv"
OUT_BASELINE_PNG = "jobcorp_baseline.png"
OUT_SENS_PNG = "jobcorp_sens.png"

MI_M = 5
MI_CYCLES = 4
BOOT_REPS = 500
BOOT_SEED = 20251103
SENS_POINTS = 11

REF_PROFILE = "modal"
T0 = 0.0
T1 = 1.0
Y_SCALE = 52.1429

PLOT_FIG_W = 13.0
PLOT_ROW_H = 0.38
PLOT_MARGIN = 1.0
PLOT_DPI = 200
PLOT_ANNOTATE = True


X_COLS = ["Z"] + [f"x{k}" for k in range(1, 8)]
PLACEHOLDER_MISS = {"x5": 2, "x6": 4, "x7": 5}


# Numerics
def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def irls_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    offset: Optional[np.ndarray] = None,
    w: Optional[np.ndarray] = None,
    reg: float = 1e-6,
    max_iter: int = 80,
    tol: float = 1e-6,
) -> np.ndarray:
    X = np.asarray(X, float)
    y = np.asarray(y, float).reshape(-1)
    n, p = X.shape

    off = np.zeros(n, float) if offset is None else np.asarray(offset, float).reshape(-1)
    wt = np.ones(n, float) if w is None else np.asarray(w, float).reshape(-1)

    beta = np.zeros(p, float)
    ridge = reg * np.eye(p)

    for _ in range(max_iter):
        eta = X @ beta + off
        mu = np.clip(sigmoid(eta), 1e-9, 1.0 - 1e-9)
        W = wt * (mu * (1.0 - mu))
        z = eta + (y - mu) / (mu * (1.0 - mu))

        XtWX = X.T @ (X * W[:, None]) + ridge
        XtWz = X.T @ (W * (z - off))
        beta_new = np.linalg.solve(XtWX, XtWz)

        if np.linalg.norm(beta_new - beta) <= tol * (1.0 + np.linalg.norm(beta)):
            return beta_new
        beta = beta_new

    return beta


def gamma_glm_log(
    X: np.ndarray,
    y: np.ndarray,
    *,
    w: Optional[np.ndarray] = None,
    reg: float = 1e-6,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> np.ndarray:
    X = np.asarray(X, float)
    y = np.asarray(y, float).reshape(-1)

    mask = np.isfinite(y) & (y > 0)
    X = X[mask]
    y = y[mask]
    if X.shape[0] == 0:
        return np.full(X.shape[1], np.nan, float)

    wt = np.ones(X.shape[0], float) if w is None else np.asarray(w, float).reshape(-1)[mask]

    XtWX = X.T @ (X * wt[:, None]) + reg * np.eye(X.shape[1])
    beta = np.linalg.solve(XtWX, X.T @ (wt * np.log(np.maximum(y, 1e-12))))

    for _ in range(max_iter):
        eta = np.clip(X @ beta, -50.0, 50.0)
        mu = np.exp(eta)
        z = eta + (y - mu) / np.maximum(mu, 1e-12)
        beta_new = np.linalg.solve(XtWX, X.T @ (wt * z))
        if np.linalg.norm(beta_new - beta) <= tol * (1.0 + np.linalg.norm(beta)):
            return beta_new
        beta = beta_new

    return beta


def design_TWX(T: np.ndarray, W: np.ndarray) -> np.ndarray:
    T = np.asarray(T, float).reshape(-1)
    W = np.asarray(W, float)
    if W.ndim == 1:
        W = W.reshape(-1, 1)
    return np.column_stack([np.ones_like(T), T, W, T[:, None] * W])


def prob_from_beta(beta: np.ndarray, w_ref: np.ndarray, t: float) -> float:
    beta = np.asarray(beta, float).reshape(-1)
    w_ref = np.asarray(w_ref, float).reshape(-1)
    g = np.concatenate(([1.0, float(t)], w_ref, float(t) * w_ref))
    return float(sigmoid(beta @ g))


def mean_pos_from_theta(theta: np.ndarray, w_ref: np.ndarray, t: float) -> float:
    theta = np.asarray(theta, float).reshape(-1)
    w_ref = np.asarray(w_ref, float).reshape(-1)
    g = np.concatenate(([1.0, float(t)], w_ref, float(t) * w_ref))
    return float(np.exp(np.clip(theta @ g, -50.0, 50.0)))


# Data prep
def prepare_jobcorp(csv_path: str, *, y_scale: float) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    df = df.rename(columns={"M": "T", "R_m": "R_t"})

    if y_scale and float(y_scale) != 1.0:
        df["Y"] = df["Y"] / float(y_scale)

    df["R_y"] = (df["R_y"].astype(int) > 0).astype(int)
    df["R_t"] = (df["R_t"].astype(int) > 0).astype(int)

    df["I_Y"] = np.where(df["R_y"] == 1, (df["Y"] > 0).astype(int), np.nan)

    df["T"] = (df["T"].fillna(0).to_numpy() > 0).astype(float)

    for col in X_COLS:
        df[col] = df[col].astype("Int64")
    for col, miss_code in PLACEHOLDER_MISS.items():
        df.loc[df[col] == miss_code, col] = pd.NA

    df["R_x"] = df[X_COLS].notna().all(axis=1).astype(int)
    return df

def collect_levels(df: pd.DataFrame) -> Dict[str, List[int]]:
    return {c: sorted(df[c].dropna().astype(int).unique().tolist()) for c in X_COLS}


def build_W(
    df: pd.DataFrame,
    levels: Dict[str, List[int]],
    *,
    keep_miss_indicator: bool,
    template_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Index]:
    X = df[X_COLS].copy()

    if keep_miss_indicator:
        for c in X_COLS:
            s = X[c].astype(object).where(X[c].notna(), "Miss")
            X[c] = pd.Categorical(s, categories=[*levels[c], "Miss"], ordered=False)
        idx = X.index
    else:
        idx = X.notna().all(axis=1)
        X = X.loc[idx]
        idx = X.index
        for c in X_COLS:
            X[c] = pd.Categorical(X[c], categories=levels[c], ordered=True)

    parts = [pd.get_dummies(X[c], prefix=c, drop_first=True, dtype=float) for c in X_COLS]
    W = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=idx)

    if template_cols is not None:
        W = W.reindex(columns=template_cols, fill_value=0.0)

    return W, idx


def compute_modal_levels(master_subset: pd.DataFrame, levels: Dict[str, List[int]]) -> Dict[str, int]:
    modal: Dict[str, int] = {}
    for c in X_COLS:
        s = master_subset[c].dropna().astype(int)
        if len(s) == 0:
            modal[c] = int(levels[c][0])
            continue
        vc = s.value_counts()
        modal[c] = int(sorted(vc[vc == vc.max()].index.astype(int).tolist())[0])
    return modal


def build_w_ref(
    levels: Dict[str, List[int]],
    W_cols: List[str],
    *,
    strategy: str,
    master_subset: pd.DataFrame,
) -> np.ndarray:
    strategy = str(strategy).lower().strip()
    if strategy == "baseline":
        return np.zeros(len(W_cols), float)

    modal = compute_modal_levels(master_subset, levels)
    one = pd.DataFrame({c: [modal[c]] for c in X_COLS})
    W_one, _ = build_W(one, levels, keep_miss_indicator=False, template_cols=W_cols)
    return W_one.to_numpy(dtype=float)[0]


# Multiple imputation
def _dummies(x: np.ndarray, cats: List[int]) -> np.ndarray:
    x = np.asarray(x)
    cols = [(x == c).astype(float) for c in cats[1:]]
    return np.column_stack(cols) if cols else np.zeros((x.shape[0], 0), float)


def _impute_binary(design: np.ndarray, y: np.ndarray, miss: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = y.astype(float, copy=True)
    if miss.sum() == 0:
        return y
    obs = ~miss
    if obs.sum() == 0:
        y[miss] = rng.binomial(1, 0.5, size=int(miss.sum())).astype(float)
        return y
    beta = irls_logistic(design[obs], y[obs])
    p = sigmoid(design[miss] @ beta)
    y[miss] = rng.binomial(1, p).astype(float)
    return y


def _impute_cat_ovr(
    design: np.ndarray,
    x: np.ndarray,
    miss: np.ndarray,
    cats: List[int],
    rng: np.random.Generator,
) -> np.ndarray:
    x = x.astype(float, copy=True)
    if miss.sum() == 0:
        return x
    obs = ~miss
    if obs.sum() == 0 or len(cats) <= 1:
        x[miss] = rng.choice(cats, size=int(miss.sum()))
        return x

    base = cats[-1]
    others = cats[:-1]

    logits = []
    for c in others:
        beta = irls_logistic(design[obs], (x[obs] == float(c)).astype(float))
        logits.append(sigmoid(design[miss] @ beta))

    if len(logits) == 0:
        x[miss] = float(base)
        return x

    P = np.column_stack(logits)
    denom = 1.0 + P.sum(axis=1, keepdims=True)
    probs = np.column_stack([P / denom, 1.0 / denom[:, 0]])

    u = rng.random(size=int(miss.sum()))
    cum = np.cumsum(probs, axis=1)
    idx = (cum < u[:, None]).sum(axis=1)
    cat_list = others + [base]
    x[miss] = np.array([cat_list[i] for i in idx], float)
    return x


def fit_beta_mi(
    df: pd.DataFrame,
    levels: Dict[str, List[int]],
    W_cols: List[str],
    *,
    variant: str,
    m: int,
    cycles: int,
    seed: int,
) -> np.ndarray:
    variant = str(variant).lower().strip()
    rng = np.random.default_rng(int(seed))

    T0 = df["T"].to_numpy(float)
    Y0 = df["I_Y"].to_numpy(float)
    X0 = {c: df[c].to_numpy("float") for c in X_COLS}

    if np.isnan(Y0).any():
        p = np.nanmean(Y0)
        p = 0.5 if not np.isfinite(p) else float(np.clip(p, 0.001, 0.999))
        Y0 = Y0.copy()
        Y0[np.isnan(Y0)] = rng.binomial(1, p, size=int(np.isnan(Y0).sum()))

    cats_map: Dict[str, List[int]] = {}
    X_init: Dict[str, np.ndarray] = {}
    for c in X_COLS:
        vals = X0[c][~np.isnan(X0[c])]
        cats = sorted({int(v) for v in vals.tolist()})
        cats_map[c] = [k for k in cats if k in levels[c]] or levels[c]
        x = X0[c].copy()
        if np.isnan(x).any():
            counts = np.array([np.sum(vals == cc) for cc in cats_map[c]], float)
            probs = counts / counts.sum() if counts.sum() > 0 else np.ones(len(cats_map[c])) / len(cats_map[c])
            x[np.isnan(x)] = rng.choice(cats_map[c], size=int(np.isnan(x).sum()), p=probs)
        X_init[c] = x.astype(float)

    def one_imputation(draw_seed: int) -> np.ndarray:
        rr = np.random.default_rng(int(draw_seed))
        T = T0.copy()
        Yb = Y0.copy()
        Xd = {c: X_init[c].copy() for c in X_COLS}

        for _ in range(max(1, int(cycles))):
            for c in X_COLS:
                miss = df[c].isna().to_numpy()
                if miss.sum() == 0:
                    continue
                if variant == "restricted":
                    design = np.column_stack([np.ones(len(T)), T])
                else:
                    parts = [_dummies(Xd[c2], cats_map[c2]) for c2 in X_COLS if c2 != c]
                    W_other = np.concatenate(parts, axis=1) if parts else np.zeros((len(T), 0))
                    design = np.column_stack([np.ones(len(T)), T, W_other, Yb])
                Xd[c] = _impute_cat_ovr(design, Xd[c], miss, cats_map[c], rr)

            X_df = pd.DataFrame(Xd).astype("Int64")
            W_df, idx = build_W(X_df, levels, keep_miss_indicator=False, template_cols=W_cols)
            W = W_df.to_numpy(float)
            idx = idx.to_numpy()

            Xy = design_TWX(T[idx], W)
            Yb[idx] = _impute_binary(Xy, Yb[idx], df.loc[idx, "I_Y"].isna().to_numpy(), rr)

        X_df = pd.DataFrame(Xd).astype("Int64")
        W_df, idx = build_W(X_df, levels, keep_miss_indicator=False, template_cols=W_cols)
        W = W_df.to_numpy(float)
        idx = idx.to_numpy()
        X_final = design_TWX(T[idx], W)
        return irls_logistic(X_final, Yb[idx])

    betas = [one_imputation(int(rng.integers(1, 2**31 - 1))) for _ in range(int(m))]
    return np.mean(np.stack(betas, axis=0), axis=0)


# EM subset
def fit_beta_em_subset(
    df: pd.DataFrame,
    levels: Dict[str, List[int]],
    W_cols: List[str],
    *,
    dag: str,
    delta: float,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> np.ndarray:
    dag = str(dag).upper().strip()

    sub = df[(df["R_t"] == 1) & (df["R_x"] == 1)].copy()
    W_df, idx = build_W(sub, levels, keep_miss_indicator=False, template_cols=W_cols)
    sub = sub.loc[idx].copy()

    T = sub["T"].to_numpy(float)
    W = W_df.to_numpy(float)
    Xy = design_TWX(T, W)

    y = sub["I_Y"].to_numpy(float)
    r = sub["R_y"].to_numpy(float)
    obs = np.isfinite(y)

    beta = irls_logistic(Xy[obs], y[obs])

    Rt = sub["R_t"].to_numpy(float)
    Rx = sub["R_x"].to_numpy(float)
    xcount = W.sum(axis=1)

    def R_design(use: np.ndarray, y_vals: np.ndarray) -> np.ndarray:
        if dag == "A1":
            return np.column_stack([np.ones(use.sum()), Rt[use], Rx[use], W[use], T[use]])
        if dag == "A2":
            return np.column_stack([np.ones(use.sum()), Rt[use], Rx[use], W[use], y_vals])
        return np.column_stack([np.ones(use.sum()), Rt[use], Rx[use], T[use], y_vals])

    phi = irls_logistic(R_design(obs, y[obs]), r[obs])

    for _ in range(int(max_iter)):
        prev = np.concatenate([beta, phi])
        miss = ~obs

        if miss.any():
            p1 = sigmoid(Xy[miss] @ beta)
            p0 = 1.0 - p1

            Z1 = R_design(miss, np.ones(int(miss.sum())))
            Z0 = R_design(miss, np.zeros(int(miss.sum())))

            if dag == "A1":
                off1 = delta * np.ones(int(miss.sum()))
                off0 = np.zeros(int(miss.sum()))
            elif dag == "A2":
                off1 = delta * T[miss]
                off0 = off1
            else:
                off1 = delta * xcount[miss]
                off0 = off1

            pr1_y1 = sigmoid(Z1 @ phi + off1)
            pr1_y0 = sigmoid(Z0 @ phi + off0)

            w1 = p1 * (1.0 - pr1_y1)
            w0 = p0 * (1.0 - pr1_y0)
            denom = np.maximum(w1 + w0, 1e-12)
            w1 /= denom
            w0 /= denom
        else:
            w1 = np.array([])
            w0 = np.array([])

        X_stack = np.vstack([Xy[obs], Xy[miss], Xy[miss]]) if miss.any() else Xy[obs]
        y_stack = np.concatenate([y[obs], np.ones(int(miss.sum())), np.zeros(int(miss.sum()))]) if miss.any() else y[obs]
        w_stack = np.concatenate([np.ones(int(obs.sum())), w1, w0]) if miss.any() else np.ones(int(obs.sum()))
        beta = irls_logistic(X_stack, y_stack, w=w_stack)

        if dag == "A1":
            off_obs = delta * y[obs]
        elif dag == "A2":
            off_obs = delta * T[obs]
        else:
            off_obs = delta * xcount[obs]

        Z_obs = R_design(obs, y[obs])

        if miss.any():
            Z1m = R_design(miss, np.ones(int(miss.sum())))
            Z0m = R_design(miss, np.zeros(int(miss.sum())))

            if dag == "A1":
                off1m = delta * np.ones(int(miss.sum()))
                off0m = np.zeros(int(miss.sum()))
            elif dag == "A2":
                off1m = delta * T[miss]
                off0m = off1m
            else:
                off1m = delta * xcount[miss]
                off0m = off1m

            Z_stack = np.vstack([Z_obs, Z1m, Z0m])
            r_stack = np.concatenate([r[obs], r[miss], r[miss]])
            wZ = np.concatenate([np.ones(int(obs.sum())), w1, w0])
            off = np.concatenate([off_obs, off1m, off0m])
        else:
            Z_stack = Z_obs
            r_stack = r[obs]
            wZ = np.ones(int(obs.sum()))
            off = off_obs

        phi = irls_logistic(Z_stack, r_stack, w=wZ, offset=off)

        curr = np.concatenate([beta, phi])
        if np.linalg.norm(curr - prev) <= tol * (1.0 + np.linalg.norm(prev)):
            break

    return beta


# NP2SLS
@dataclass(frozen=True)
class NP2SLSHP:
    B: float = 200.0
    beta_ridge: float = 0.01
    pi_min: float = 0.001
    prob_clip_eps: float = 1e-4


def _weighted_mean(y: np.ndarray, w: np.ndarray) -> float:
    y = np.asarray(y, float).reshape(-1)
    w = np.asarray(w, float).reshape(-1)
    m = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if m.sum() == 0:
        return float("nan")
    return float(np.sum(w[m] * y[m]) / np.sum(w[m]))


def _ess(w: np.ndarray) -> float:
    w = np.asarray(w, float).reshape(-1)
    w = w[np.isfinite(w) & (w > 0)]
    if w.size == 0:
        return float("nan")
    s1 = float(w.sum())
    s2 = float((w * w).sum())
    return float((s1 * s1) / s2) if s2 > 0 else float("nan")


def _solve_l2_constrained_ls(A: np.ndarray, b: np.ndarray, B: float) -> np.ndarray:
    A = np.asarray(A, float)
    b = np.asarray(b, float).reshape(-1)

    beta0 = np.linalg.lstsq(A, b, rcond=None)[0]
    if float(beta0 @ beta0) <= float(B) + 1e-10:
        return beta0

    if B <= 1e-14:
        return np.zeros(A.shape[1], float)

    AtA = A.T @ A + 1e-12 * np.eye(A.shape[1])
    Atb = A.T @ b

    def ridge(lam: float) -> np.ndarray:
        return np.linalg.solve(AtA + lam * np.eye(AtA.shape[0]), Atb)

    lam_lo, lam_hi = 0.0, 1e-8
    for _ in range(80):
        bh = ridge(lam_hi)
        if float(bh @ bh) <= B:
            break
        lam_hi *= 2.0

    beta = bh
    for _ in range(80):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        bm = ridge(lam_mid)
        if float(bm @ bm) > B:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid
            beta = bm
    return beta


def _project_weights(w_raw: np.ndarray, pi_min: float) -> Tuple[np.ndarray, Dict[str, float]]:
    w_raw = np.asarray(w_raw, float).reshape(-1)
    wmax = float(1.0 / max(float(pi_min), 1e-12))

    w = np.where(np.isfinite(w_raw) & (w_raw > 0), w_raw, 1.0)
    clip_hi = w > wmax
    w = np.clip(w, 1.0, wmax)

    n = max(int(w.size), 1)
    diag = {
        "invalid_share": float(np.mean(~(np.isfinite(w_raw) & (w_raw > 0)))) if w_raw.size else float("nan"),
        "clip_hi_share": float(np.sum(clip_hi) / n),
    }
    return w, diag


def _weight_diag(w_raw: np.ndarray, w_proj: np.ndarray) -> Dict[str, float]:
    w_raw = np.asarray(w_raw, float).reshape(-1)
    w_proj = np.asarray(w_proj, float).reshape(-1)
    raw_f = np.isfinite(w_raw)
    return {
        "w_proj_n": float(w_proj.size),
        "w_proj_ess": float(_ess(w_proj)),
        "w_raw_lt1_share": float(np.mean(raw_f & (w_raw < 1.0))) if w_raw.size else float("nan"),
    }


def _profile_codes(df: pd.DataFrame, cols: List[str]) -> Tuple[np.ndarray, Dict[Tuple[int, ...], int]]:
    mask = df[cols].notna().all(axis=1)
    tuples = [tuple(map(int, row)) for row in df.loc[mask, cols].astype(int).to_numpy()]
    codes, uniques = pd.factorize(pd.Index(tuples), sort=False)
    out = np.full(len(df), -1, int)
    out[mask.to_numpy()] = codes.astype(int)
    mapping = {tuple(v): int(i) for i, v in enumerate(list(uniques))}
    return out, mapping


def _np2sls_beta_A2(
    X_id: np.ndarray,
    T: np.ndarray,
    RY: np.ndarray,
    Yb: np.ndarray,
    I11: np.ndarray,
    ref_code: int,
    hp: NP2SLSHP,
) -> Tuple[np.ndarray, float]:
    mask = I11 & (X_id == int(ref_code)) & np.isfinite(T)
    n = int(mask.sum())
    if n < 10:
        return np.array([np.nan, np.nan], float), float("nan")

    eps = float(hp.prob_clip_eps)

    resp = mask & (RY == 1) & np.isfinite(Yb)
    m_uncond = float(np.mean(Yb[resp])) if resp.sum() else 0.5
    m_uncond = float(np.clip(m_uncond, eps, 1.0 - eps))

    pt10 = np.zeros(2, float)
    pt11 = np.zeros(2, float)
    H = np.zeros((2, 2), float)

    for zi, z in enumerate([0.0, 1.0]):
        mz = mask & (T == z)
        pt10[zi] = float(np.sum(mz & (RY == 0)) / n)
        pt11[zi] = float(np.sum(mz & (RY == 1)) / n)

        respz = mz & (RY == 1) & np.isfinite(Yb)
        m = float(np.mean(Yb[respz])) if respz.sum() >= 5 else m_uncond
        m = float(np.clip(m, eps, 1.0 - eps))
        H[zi, :] = [1.0 - m, m]

    A = pt11.reshape(-1, 1) * H
    b = pt10

    if hp.beta_ridge > 0:
        A = np.vstack([A, math.sqrt(hp.beta_ridge) * np.eye(2)])
        b = np.concatenate([b, np.zeros(2)])

    beta = _solve_l2_constrained_ls(A, b, float(hp.B))
    resid = (pt11.reshape(-1, 1) * H) @ beta - pt10
    sse = float(np.mean(resid * resid))
    return beta, sse


def _np2sls_beta_A3(
    X_id: np.ndarray,
    T: np.ndarray,
    RY: np.ndarray,
    Yb: np.ndarray,
    I11: np.ndarray,
    n_profiles: int,
    hp: NP2SLSHP,
) -> Tuple[Dict[int, np.ndarray], float]:
    eps = float(hp.prob_clip_eps)
    out: Dict[int, np.ndarray] = {}
    sse_total = 0.0

    for tw in [0, 1]:
        mask = I11 & (T == float(tw)) & (X_id >= 0)
        n = int(mask.sum())
        if n < 20:
            out[tw] = np.array([np.nan, np.nan], float)
            continue

        codes = X_id[mask]
        r = RY[mask]

        if np.sum(r == 0) == 0:
            out[tw] = np.zeros(2, float)
            continue

        cnt0 = np.bincount(codes[r == 0], minlength=int(n_profiles)).astype(float)
        cnt1 = np.bincount(codes[r == 1], minlength=int(n_profiles)).astype(float)

        cats = np.where(cnt0 > 0)[0]
        if cats.size < 2:
            out[tw] = np.array([np.nan, np.nan], float)
            continue

        pt10 = cnt0[cats] / n
        pt11 = cnt1[cats] / n

        y_resp = Yb[mask][r == 1]
        m_uncond = float(np.mean(y_resp)) if y_resp.size else 0.5
        m_uncond = float(np.clip(m_uncond, eps, 1.0 - eps))

        sumy = np.bincount(codes[r == 1], weights=Yb[mask][r == 1], minlength=int(n_profiles)).astype(float)
        m_cat = sumy[cats] / np.maximum(cnt1[cats], 1.0)
        m_cat[(cnt1[cats] < 5) | (~np.isfinite(m_cat))] = m_uncond
        m_cat = np.clip(m_cat, eps, 1.0 - eps)

        H = np.column_stack([1.0 - m_cat, m_cat])
        A = pt11.reshape(-1, 1) * H
        b = pt10

        if hp.beta_ridge > 0:
            A = np.vstack([A, math.sqrt(hp.beta_ridge) * np.eye(2)])
            b = np.concatenate([b, np.zeros(2)])

        beta = _solve_l2_constrained_ls(A, b, float(hp.B))
        out[tw] = beta

        resid = (pt11.reshape(-1, 1) * H) @ beta - pt10
        sse = float(np.mean(resid * resid))
        sse_total += sse

    return out, float(sse_total)


def np2sls_prob_cate(
    X_id: np.ndarray,
    T: np.ndarray,
    R_x: np.ndarray,
    R_t: np.ndarray,
    R_y: np.ndarray,
    Y_bin: np.ndarray,
    *,
    ref_code: int,
    hp: NP2SLSHP,
    dag: str,
    n_profiles: int,
) -> Tuple[float, float, float, Dict[str, float]]:
    dag = str(dag).upper().strip()

    X_id = np.asarray(X_id, int)
    T = np.asarray(T, float)
    R_x = np.asarray(R_x, int)
    R_t = np.asarray(R_t, int)
    R_y = np.asarray(R_y, int)
    Yb = (np.asarray(Y_bin, float) > 0.5).astype(float)

    I11 = (R_x == 1) & (R_t == 1) & (X_id >= 0) & np.isfinite(T)
    cc_ref = (R_x == 1) & (R_t == 1) & (R_y == 1) & (X_id == int(ref_code)) & np.isfinite(T) & np.isfinite(Yb)

    y_cc = Yb[cc_ref]
    t_cc = T[cc_ref]

    if dag == "A1":
        w_proj = np.ones(int(y_cc.size), float)
        p0 = float(np.mean(y_cc[t_cc == 0.0])) if np.sum(t_cc == 0.0) else float("nan")
        p1 = float(np.mean(y_cc[t_cc == 1.0])) if np.sum(t_cc == 1.0) else float("nan")
        cate = float(p1 - p0) if np.isfinite(p0) and np.isfinite(p1) else float("nan")
        diag = _weight_diag(w_proj, w_proj)
        diag.update({"step2_sse": float("nan"), "clip_hi_share": 0.0, "invalid_share": 0.0})
        return p0, p1, cate, diag

    if dag == "A2":
        beta, sse = _np2sls_beta_A2(X_id, T, R_y, Yb, I11, ref_code=int(ref_code), hp=hp)
        if not np.isfinite(beta).all():
            return float("nan"), float("nan"), float("nan"), {"step2_sse": float(sse)}

        zeta = beta[0] + y_cc * (beta[1] - beta[0])
        w_raw = 1.0 + zeta
        w_proj, proj = _project_weights(w_raw, hp.pi_min)

        p0 = _weighted_mean(y_cc[t_cc == 0.0], w_proj[t_cc == 0.0])
        p1 = _weighted_mean(y_cc[t_cc == 1.0], w_proj[t_cc == 1.0])
        cate = float(p1 - p0) if np.isfinite(p0) and np.isfinite(p1) else float("nan")

        diag = _weight_diag(w_raw, w_proj)
        diag.update({"step2_sse": float(sse), **proj})
        return float(p0), float(p1), float(cate), diag

    if dag == "A3":
        beta_by_t, sse = _np2sls_beta_A3(X_id, T, R_y, Yb, I11, int(n_profiles), hp)
        w_raw = np.full(int(y_cc.size), np.nan, float)
        for tw in [0, 1]:
            beta = beta_by_t.get(tw)
            sel = t_cc == float(tw)
            if beta is None or (not np.isfinite(beta).all()) or sel.sum() == 0:
                continue
            zeta = beta[0] + y_cc[sel] * (beta[1] - beta[0])
            w_raw[sel] = 1.0 + zeta

        w_proj, proj = _project_weights(w_raw, hp.pi_min)
        p0 = _weighted_mean(y_cc[t_cc == 0.0], w_proj[t_cc == 0.0])
        p1 = _weighted_mean(y_cc[t_cc == 1.0], w_proj[t_cc == 1.0])
        cate = float(p1 - p0) if np.isfinite(p0) and np.isfinite(p1) else float("nan")

        diag = _weight_diag(w_raw, w_proj)
        diag.update({"step2_sse": float(sse), **proj})
        return float(p0), float(p1), float(cate), diag

    raise ValueError(f"Unknown dag={dag!r}")


def select_np2sls_hyperparams(
    X_id: np.ndarray,
    T: np.ndarray,
    R_x: np.ndarray,
    R_t: np.ndarray,
    R_y: np.ndarray,
    Y_bin: np.ndarray,
    *,
    ref_code: int,
    dag: str,
    n_profiles: int,
) -> NP2SLSHP:
    Bs = [50.0, 100.0, 200.0, 400.0, 800.0, 1e12]
    ridges = [0.0, 0.01, 0.05]
    pis = [0.001, 0.002, 0.005, 0.01]

    best_hp = NP2SLSHP()
    best_obj = float("inf")

    for B in Bs:
        for r in ridges:
            for pi in pis:
                hp = NP2SLSHP(B=B, beta_ridge=r, pi_min=pi)
                p0, p1, cate, diag = np2sls_prob_cate(
                    X_id, T, R_x, R_t, R_y, Y_bin,
                    ref_code=ref_code, hp=hp, dag=dag, n_profiles=n_profiles,
                )

                if not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(cate)):
                    continue

                sse = float(diag.get("step2_sse", 1.0))
                ess = float(diag.get("w_proj_ess", 0.0))
                n_cc = float(diag.get("w_proj_n", 1.0))
                ess_ratio = ess / n_cc if (np.isfinite(ess) and np.isfinite(n_cc) and n_cc > 0) else 0.0

                clip_hi = float(diag.get("clip_hi_share", 1.0))
                invalid = float(diag.get("invalid_share", 1.0))
                lt1 = float(diag.get("w_raw_lt1_share", 1.0))

                obj = sse + 0.5 * clip_hi + 5.0 * invalid + 2.0 * lt1 + 0.5 * max(0.0, 1.0 - ess_ratio)
                if obj < best_obj:
                    best_obj = obj
                    best_hp = hp

    return best_hp


def np_pos_mean_cc(
    X_id: np.ndarray,
    T: np.ndarray,
    R_x: np.ndarray,
    R_t: np.ndarray,
    R_y: np.ndarray,
    Y_cont: np.ndarray,
    *,
    ref_code: int,
) -> Tuple[float, float]:
    X_id = np.asarray(X_id, int)
    T = np.asarray(T, float)
    R_x = np.asarray(R_x, int)
    R_t = np.asarray(R_t, int)
    R_y = np.asarray(R_y, int)
    Yc = np.asarray(Y_cont, float)

    cc = (R_x == 1) & (R_t == 1) & (R_y == 1) & (X_id == int(ref_code)) & np.isfinite(T) & np.isfinite(Yc) & (Yc > 0)
    mu0 = float(np.mean(Yc[cc & (T == 0.0)])) if np.sum(cc & (T == 0.0)) else float("nan")
    mu1 = float(np.mean(Yc[cc & (T == 1.0)])) if np.sum(cc & (T == 1.0)) else float("nan")
    return mu0, mu1


# Analysis
def run_analysis(
    csv_path: str,
    *,
    mi_m: int,
    mi_cycles: int,
    sens_points: int,
    cate_ref: str,
    t0: float,
    t1: float,
    boot_reps: int,
    boot_seed: int,
    y_scale: float,
) -> str:
    df = prepare_jobcorp(csv_path, y_scale=y_scale)

    master = df[(df["R_t"] == 1) & (df["R_x"] == 1)].copy()
    levels = collect_levels(master)

    W_drop, _ = build_W(master, levels, keep_miss_indicator=False)
    force_miss = pd.DataFrame({c: [pd.NA] for c in X_COLS})
    W_miss, _ = build_W(force_miss, levels, keep_miss_indicator=True)
    W_cols = list(dict.fromkeys([*W_drop.columns.tolist(), *W_miss.columns.tolist()]))

    w_ref = build_w_ref(levels, W_cols, strategy=cate_ref, master_subset=master)

    K = len(W_cols)
    p = 2 + 2 * K

    def nan_beta() -> np.ndarray:
        return np.full(p, np.nan, float)

    def fit_cca(local_df: pd.DataFrame, *, keep_miss: bool) -> np.ndarray:
        sub = local_df[(local_df["R_t"] == 1) & (local_df["R_y"] == 1)].copy()
        W_df, idx = build_W(sub, levels, keep_miss_indicator=keep_miss, template_cols=W_cols)
        if len(idx) < 5:
            return nan_beta()
        sub = sub.loc[idx]
        X = design_TWX(sub["T"].to_numpy(float), W_df.to_numpy(float))
        yb = sub["I_Y"].to_numpy(float)
        return irls_logistic(X, yb)

    def fit_mi(local_df: pd.DataFrame, *, variant: str, seed: int) -> np.ndarray:
        return fit_beta_mi(local_df, levels, W_cols, variant=variant, m=mi_m, cycles=mi_cycles, seed=seed)

    def fit_em(local_df: pd.DataFrame, *, dag: str, delta: float) -> np.ndarray:
        return fit_beta_em_subset(local_df, levels, W_cols, dag=dag, delta=float(delta))

    def fit_gamma(local_df: pd.DataFrame, *, keep_miss: bool) -> np.ndarray:
        sub = local_df[(local_df["R_t"] == 1) & (local_df["R_y"] == 1) & (local_df["Y"] > 0)].copy()
        W_df, idx = build_W(sub, levels, keep_miss_indicator=keep_miss, template_cols=W_cols)
        if len(idx) < 10:
            return nan_beta()
        sub = sub.loc[idx]
        X = design_TWX(sub["T"].to_numpy(float), W_df.to_numpy(float))
        y = sub["Y"].to_numpy(float)
        return gamma_glm_log(X, y)

    theta_drop = fit_gamma(df, keep_miss=False)
    theta_keep = fit_gamma(df, keep_miss=True)

    def theta_for(key: str) -> np.ndarray:
        return theta_keep if key == "XMI_CCA" else theta_drop

    grid = np.linspace(-2.0, 2.0, int(sens_points))

    fit_fns: Dict[str, callable] = {
        "CCA": lambda d, seed: fit_cca(d, keep_miss=False),
        "XMI_CCA": lambda d, seed: fit_cca(d, keep_miss=True),
        "MI_restricted": lambda d, seed: fit_mi(d, variant="restricted", seed=int(seed)),
        "MI_allvars": lambda d, seed: fit_mi(d, variant="allvars", seed=int(seed)),
    }
    for dag in ["A1", "A2", "A3"]:
        for delta in grid:
            k = f"EM_{dag}_d{float(delta):+.6f}"
            fit_fns[k] = (lambda d, seed, dag=dag, delta=float(delta): fit_em(d, dag=dag, delta=delta))

    keys = list(fit_fns.keys())

    if str(cate_ref).lower().strip() == "baseline":
        ref_levels = {c: int(levels[c][0]) for c in X_COLS}
    else:
        ref_levels = compute_modal_levels(master, levels)

    X_id, xid_map = _profile_codes(df, X_COLS)
    df["_Xid"] = X_id
    ref_tuple = tuple(int(ref_levels[c]) for c in X_COLS)
    ref_code = int(xid_map.get(ref_tuple, -1))
    n_profiles = int(len(xid_map))

    X_id_arr = df["_Xid"].to_numpy(int)
    T_arr = df["T"].to_numpy(float)
    R_x_arr = df["R_x"].to_numpy(int)
    R_t_arr = df["R_t"].to_numpy(int)
    R_y_arr = df["R_y"].to_numpy(int)
    Y_bin_arr = df["I_Y"].to_numpy(float)
    Y_cont_arr = df["Y"].to_numpy(float)

    hp_A2 = select_np2sls_hyperparams(
        X_id_arr, T_arr, R_x_arr, R_t_arr, R_y_arr, Y_bin_arr,
        ref_code=ref_code, dag="A2", n_profiles=n_profiles,
    )
    hp_A3 = select_np2sls_hyperparams(
        X_id_arr, T_arr, R_x_arr, R_t_arr, R_y_arr, Y_bin_arr,
        ref_code=ref_code, dag="A3", n_profiles=n_profiles,
    )
    hp_A1 = NP2SLSHP()

    np2sls_keys = ["NP2SLS_A1", "NP2SLS_A2", "NP2SLS_A3"]

    point: Dict[str, Dict[str, float]] = {}

    for key in keys:
        seed = 20251101 if key == "MI_restricted" else 20251102 if key == "MI_allvars" else 0
        beta = fit_fns[key](df, seed)
        p0 = prob_from_beta(beta, w_ref, t0)
        p1 = prob_from_beta(beta, w_ref, t1)

        th = theta_for(key)
        mu0 = mean_pos_from_theta(th, w_ref, t0)
        mu1 = mean_pos_from_theta(th, w_ref, t1)

        EY0 = p0 * mu0
        EY1 = p1 * mu1
        point[key] = {
            "P_pos_t0": float(p0),
            "P_pos_t1": float(p1),
            "Mu_pos_t0": float(mu0),
            "Mu_pos_t1": float(mu1),
            "E_Y_t0": float(EY0),
            "E_Y_t1": float(EY1),
            "Delta_EY": float(EY1 - EY0),
        }

    mu0_np, mu1_np = np_pos_mean_cc(
        X_id_arr, T_arr, R_x_arr, R_t_arr, R_y_arr, Y_cont_arr, ref_code=ref_code
    )

    for dag, hp, key in [("A1", hp_A1, "NP2SLS_A1"), ("A2", hp_A2, "NP2SLS_A2"), ("A3", hp_A3, "NP2SLS_A3")]:
        p0, p1, _, _ = np2sls_prob_cate(
            X_id_arr, T_arr, R_x_arr, R_t_arr, R_y_arr, Y_bin_arr,
            ref_code=ref_code, hp=hp, dag=dag, n_profiles=n_profiles,
        )
        EY0 = p0 * mu0_np
        EY1 = p1 * mu1_np
        point[key] = {
            "P_pos_t0": float(p0),
            "P_pos_t1": float(p1),
            "Mu_pos_t0": float(mu0_np),
            "Mu_pos_t1": float(mu1_np),
            "E_Y_t0": float(EY0),
            "E_Y_t1": float(EY1),
            "Delta_EY": float(EY1 - EY0),
        }

    rng = np.random.default_rng(int(boot_seed))
    n = len(df)
    all_keys = keys + np2sls_keys
    boot_d = np.full((int(boot_reps), len(all_keys)), np.nan, float)

    def boot_ci(x: np.ndarray) -> Tuple[float, float, float, int]:
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if x.size < 2:
            return float("nan"), float("nan"), float("nan"), int(x.size)
        se = float(np.std(x, ddof=1))
        lo = float(np.quantile(x, 0.025))
        hi = float(np.quantile(x, 0.975))
        return se, lo, hi, int(x.size)

    for b in range(int(boot_reps)):
        idx = rng.integers(0, n, size=n)
        dfb = df.iloc[idx].reset_index(drop=True)

        th_drop_b = fit_gamma(dfb, keep_miss=False)
        th_keep_b = fit_gamma(dfb, keep_miss=True)
        mu0_drop_b = mean_pos_from_theta(th_drop_b, w_ref, t0)
        mu1_drop_b = mean_pos_from_theta(th_drop_b, w_ref, t1)
        mu0_keep_b = mean_pos_from_theta(th_keep_b, w_ref, t0)
        mu1_keep_b = mean_pos_from_theta(th_keep_b, w_ref, t1)

        mu0_np_b, mu1_np_b = np_pos_mean_cc(
            dfb["_Xid"].to_numpy(int),
            dfb["T"].to_numpy(float),
            dfb["R_x"].to_numpy(int),
            dfb["R_t"].to_numpy(int),
            dfb["R_y"].to_numpy(int),
            dfb["Y"].to_numpy(float),
            ref_code=ref_code,
        )

        for j, key in enumerate(keys):
            method_seed = int((int(boot_seed) + 1000 * (b + 1) + j) % (2**31 - 1))
            beta = fit_fns[key](dfb, method_seed)
            p0 = prob_from_beta(beta, w_ref, t0)
            p1 = prob_from_beta(beta, w_ref, t1)

            if key == "XMI_CCA":
                mu0, mu1 = mu0_keep_b, mu1_keep_b
            else:
                mu0, mu1 = mu0_drop_b, mu1_drop_b

            if np.isfinite(p0) and np.isfinite(p1) and np.isfinite(mu0) and np.isfinite(mu1):
                boot_d[b, j] = p1 * mu1 - p0 * mu0

        hps = {"NP2SLS_A1": hp_A1, "NP2SLS_A2": hp_A2, "NP2SLS_A3": hp_A3}
        dags = {"NP2SLS_A1": "A1", "NP2SLS_A2": "A2", "NP2SLS_A3": "A3"}
        for k_i, np_key in enumerate(np2sls_keys):
            j = len(keys) + k_i
            p0, p1, _, _ = np2sls_prob_cate(
                dfb["_Xid"].to_numpy(int),
                dfb["T"].to_numpy(float),
                dfb["R_x"].to_numpy(int),
                dfb["R_t"].to_numpy(int),
                dfb["R_y"].to_numpy(int),
                dfb["I_Y"].to_numpy(float),
                ref_code=ref_code,
                hp=hps[np_key],
                dag=dags[np_key],
                n_profiles=n_profiles,
            )
            if np.isfinite(p0) and np.isfinite(p1) and np.isfinite(mu0_np_b) and np.isfinite(mu1_np_b):
                boot_d[b, j] = p1 * mu1_np_b - p0 * mu0_np_b

    boot_stats: Dict[str, Dict[str, float]] = {}
    for j, key in enumerate(all_keys):
        se, lo, hi, n_ok = boot_ci(boot_d[:, j])
        boot_stats[key] = {
            "SE_Delta_EY": se,
            "Delta_EY_CI_lower": lo,
            "Delta_EY_CI_upper": hi,
            "Boot_valid_Delta_EY": float(n_ok),
        }

    rows: List[Dict] = []

    def add_row(block: str, method: str, key: str, *, estimator=None, dag=None, delta=None):
        base = {
            "Block": block,
            "Method": method,
            **{k: point.get(key, {}).get(k, np.nan) for k in [
                "P_pos_t0", "P_pos_t1", "Mu_pos_t0", "Mu_pos_t1", "E_Y_t0", "E_Y_t1", "Delta_EY"
            ]},
            **boot_stats.get(key, {"SE_Delta_EY": np.nan, "Delta_EY_CI_lower": np.nan, "Delta_EY_CI_upper": np.nan, "Boot_valid_Delta_EY": np.nan}),
            "cate_ref": cate_ref,
            "t0": float(t0),
            "t1": float(t1),
            "y_scale": float(y_scale),
            "Boot_reps": int(boot_reps),
            "Boot_seed": int(boot_seed),
            "Estimator": estimator,
            "DAG": dag,
            "delta": delta,
        }
        rows.append(base)

    add_row("BASE", "CCA (Y=bin)", "CCA")
    add_row("BASE", "X-miss-ind + CCA (Y=bin)", "XMI_CCA")
    add_row("BASE", "MI (restricted) (Y=bin)", "MI_restricted")
    add_row("BASE", "MI (all) (Y=bin)", "MI_allvars")
    add_row("BASE", "NP2SLS A1 (Y=bin)", "NP2SLS_A1")
    add_row("BASE", "NP2SLS A2 (Y=bin)", "NP2SLS_A2")
    add_row("BASE", "NP2SLS A3 (Y=bin)", "NP2SLS_A3")

    for dag in ["A1", "A2", "A3"]:
        key0 = f"EM_{dag}_d{0.0:+.6f}"
        add_row("BASE", f"EM subset {dag} (Y=bin, Rx=Rt=1)", key0)

    for dag in ["A1", "A2", "A3"]:
        for delta in grid:
            key = f"EM_{dag}_d{float(delta):+.6f}"
            add_row(
                "EM_SENS",
                f"EM subset {dag} (Y=bin, Rx=Rt=1)",
                key,
                estimator="param",
                dag=dag,
                delta=float(delta),
            )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    return OUT_CSV


# Plotting
BASELINE_ORDER = [
    "CCA",
    "X-miss-ind + CCA",
    "MI (restricted)",
    "MI (all)",
    "Para A1",
    "Para A2",
    "Para A3",
    "NP A1",
    "NP A2",
    "NP A3",
]


def _tau_label(t0: float, t1: float, *, include_delta: bool) -> str:
    a = int(round(float(t1))) if abs(float(t1) - round(float(t1))) < 1e-10 else float(t1)
    b = int(round(float(t0))) if abs(float(t0) - round(float(t0))) < 1e-10 else float(t0)
    if include_delta:
        return rf"$\tau_{{{a},{b}}}(x_{{\mathrm{{ref}}}};\delta)$"
    return rf"$\tau_{{{a},{b}}}(x_{{\mathrm{{ref}}}})$"


def _format_ci(val: float, lo: float, hi: float, *, d: int = 2) -> str:
    if not (np.isfinite(val) and np.isfinite(lo) and np.isfinite(hi)):
        return "NA"
    return f"{val:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def plot_baseline(results_csv: str, out_png: str) -> None:
    df = pd.read_csv(results_csv)
    base = df[df["Block"] == "BASE"].copy()

    base["Label"] = base["Method"].str.replace(r"\s*\(Y=bin.*\)", "", regex=True)
    base["Label"] = base["Label"].str.replace("NP2SLS", "NP", regex=False)
    base["Label"] = base["Label"].str.replace("EM subset", "Para", regex=False)

    base["Label"] = pd.Categorical(base["Label"], categories=BASELINE_ORDER, ordered=True)
    base = base.sort_values("Label")

    labels = base["Label"].astype(str).tolist()
    val = base["Delta_EY"].to_numpy(float)
    lo = base["Delta_EY_CI_lower"].to_numpy(float)
    hi = base["Delta_EY_CI_upper"].to_numpy(float)

    ys = np.arange(len(labels))

    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(labels))]

    xmin = float(np.nanmin(lo))
    xmax = float(np.nanmax(hi))
    span = max(xmax - 0.0, 1.0)
    xlim = (-max(0.5, 0.02 * span), xmax + 0.08 * span)

    fig_h = max(4.5, float(PLOT_ROW_H) * len(labels))
    fig_w = max(6.5, float(PLOT_FIG_W) * 0.55)

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    for i, lab in enumerate(labels):
        xerr = np.array([[val[i] - lo[i]], [hi[i] - val[i]]])
        ax.errorbar(val[i], ys[i], xerr=xerr, fmt="o", capsize=4, linestyle="none", color=colors[i], clip_on=False)

        if PLOT_ANNOTATE:
            ax.text(val[i], ys[i] - 0.30, _format_ci(val[i], lo[i], hi[i]), ha="center", va="bottom", fontsize=10)

    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlabel(_tau_label(float(df["t0"].iloc[0]), float(df["t1"].iloc[0]), include_delta=False))
    ax.set_ylabel("")

    ax.set_ylim(len(labels) - 1 + float(PLOT_MARGIN), -float(PLOT_MARGIN))
    ax.set_xlim(*xlim)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.7)

    fig.savefig(out_png, dpi=int(PLOT_DPI), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_sensitivity(results_csv: str, out_png: str) -> None:
    df = pd.read_csv(results_csv)
    em = df[df["Block"] == "EM_SENS"].copy()
    em = em[em["Estimator"].fillna("").astype(str) == "param"].copy()

    em["delta"] = pd.to_numeric(em["delta"], errors="coerce")

    sigma = sorted([float(x) for x in em["delta"].dropna().unique().tolist()])
    ys = np.arange(len(sigma))
    ylabels = [rf"$\delta\!=\!{s:.2f}$" for s in sigma]

    panels = {}
    for dag in ["A1", "A2", "A3"]:
        sub = em[em["DAG"].astype(str) == dag].sort_values("delta").drop_duplicates(["delta"])
        sub = sub.set_index("delta")
        panels[dag] = pd.DataFrame({
            "Value": [float(sub.loc[s, "Delta_EY"]) if s in sub.index else np.nan for s in sigma],
            "Lo": [float(sub.loc[s, "Delta_EY_CI_lower"]) if s in sub.index else np.nan for s in sigma],
            "Hi": [float(sub.loc[s, "Delta_EY_CI_upper"]) if s in sub.index else np.nan for s in sigma],
        })

    all_lo = np.concatenate([panels[d]["Lo"].to_numpy(float) for d in panels])
    all_hi = np.concatenate([panels[d]["Hi"].to_numpy(float) for d in panels])
    xmin = float(np.nanmin(all_lo))
    xmax = float(np.nanmax(all_hi))
    span = max(xmax - 0.0, 1.0)
    xlim = (-max(0.5, 0.02 * span), xmax + 0.08 * span)

    fig_h = max(4.5, float(PLOT_ROW_H) * len(ylabels))
    fig_w = float(PLOT_FIG_W)

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    })

    cmap = plt.get_cmap("tab10")
    color_map = {"A1": cmap(4), "A2": cmap(5), "A3": cmap(6)}

    fig, axs = plt.subplots(1, 3, figsize=(fig_w, fig_h), sharey=True, gridspec_kw={"wspace": 0.03})

    for i, dag in enumerate(["A1", "A2", "A3"]):
        ax = axs[i]
        d = panels[dag]
        val = d["Value"].to_numpy(float)
        lo = d["Lo"].to_numpy(float)
        hi = d["Hi"].to_numpy(float)
        xerr = np.vstack([val - lo, hi - val])

        ax.errorbar(val, ys, xerr=xerr, fmt="o", capsize=4, linestyle="none", color=color_map[dag], clip_on=False)

        ax.set_xlim(*xlim)
        ax.set_ylim(len(ylabels) - 1 + float(PLOT_MARGIN), -float(PLOT_MARGIN))
        ax.set_title(dag)
        ax.grid(True, axis="x", linestyle=":", linewidth=0.7)

        if i == 0:
            ax.set_yticks(ys)
            ax.set_yticklabels(ylabels)
        else:
            ax.set_yticks(ys)
            ax.tick_params(axis="y", which="both", labelleft=False, length=0)

        if PLOT_ANNOTATE:
            for j, y in enumerate(ys):
                txt = _format_ci(val[j], lo[j], hi[j])
                if txt != "NA":
                    ax.text(val[j], y - 0.30, txt, ha="center", va="bottom", fontsize=10)

    fig.supxlabel(_tau_label(float(df["t0"].iloc[0]), float(df["t1"].iloc[0]), include_delta=True))
    fig.savefig(out_png, dpi=int(PLOT_DPI), bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)


# Entry point
def run() -> Tuple[str, str, str]:
    if os.path.exists(OUT_CSV):
        results_csv = OUT_CSV
    else:
        results_csv = run_analysis(
            csv_path=CSV_PATH,
            mi_m=MI_M,
            mi_cycles=MI_CYCLES,
            sens_points=SENS_POINTS,
            cate_ref=REF_PROFILE,
            t0=T0,
            t1=T1,
            boot_reps=BOOT_REPS,
            boot_seed=BOOT_SEED,
            y_scale=Y_SCALE,
        )

    plot_baseline(results_csv, OUT_BASELINE_PNG)
    plot_sensitivity(results_csv, OUT_SENS_PNG)
    return results_csv, OUT_BASELINE_PNG, OUT_SENS_PNG


if __name__ == "__main__":
    run()

